"""Per-workbook summaries for the robustness and control experiments."""

import re
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from .metrics import accuracy_at_budget, budget_accuracy, mean_accuracy
from .protocols import (
    BASE_METHODS,
    COMPARISONS,
    CONTROL,
    LITE,
    MEMORY,
    ROBUSTNESS,
    VALIDATION_METHODS,
)

COST = "cumulative_system_cost"


def reference(cfg, filename):
    path = Path(cfg["result_dir"]) / filename
    if not path.exists():
        print(f"Skipping comparisons with {path.name} (file unavailable).")
        return None
    try:
        with pd.ExcelFile(path, engine="openpyxl") as book:
            config = book.parse("config", dtype=str, keep_default_na=False).set_index("key")[
                "value"
            ]
            skip = {
                "device",
                "data_dir",
                "result_dir",
                "excel_name",
                "save_diagnostics",
                "print_every",
                "download_data",
                "dataset",
            }
            differences = [k for k in cfg if k not in skip and str(cfg[k]) != config.get(k)]
            if differences:
                print(f"Skipping {path.name}, settings differ in {differences}.")
                return None
            return book.parse("trajectory")
    except (OSError, BadZipFile, ValueError, KeyError) as exc:
        print(f"Cannot read {path.name} for comparison ({exc}).")
        return None


def select_curves(frame, scenario, methods, seeds):
    if frame is None:
        return {}
    if "scenario" in frame:
        frame = frame[frame["scenario"] == scenario]
    runs = frame[frame["method"].isin(methods)].groupby(["method", "seed"], sort=False)
    curves = {key: sub.sort_values("round") for key, sub in runs}
    if set(curves) != {(method, seed) for method in methods for seed in seeds}:
        return {}
    return curves


def table2_sheet(table, values, scenarios):
    out = table.pivot(index="scenario", columns="method", values=values)
    order = [s["scenario"] for s in scenarios]
    if "alpha=0.30" not in order:
        order.insert(1, "alpha=0.30")
    out = out.reindex(
        index=[s for s in order if s in out.index],
        columns=[m for m in ROBUSTNESS if m in out.columns],
    ).fillna("–")
    out.columns = [re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") for name in out.columns]
    return out.reset_index()


def cifar_budgets(summary, traj, cfg):
    summary = summary[summary["method"].isin(BASE_METHODS)]
    traj = traj[traj["method"].isin(BASE_METHODS)]
    source = reference(cfg, "exp1_accuracy_system_cost_CIFAR10.xlsx")
    curves = select_curves(source, "main", BASE_METHODS, cfg["seeds"])
    if not curves:
        return budget_accuracy(summary, traj)

    # Only validation-aware policies change when the held-out subset changes.
    base = pd.concat(curves.values(), ignore_index=True).assign(scenario="alpha=0.30")
    totals = base.groupby(["scenario", "method", "seed"], as_index=False)[COST].max()
    totals = totals.rename(columns={COST: "total_system_cost"})
    validation = {"val-size-1%", "label-skewed-val"}.intersection(summary["scenario"])
    budgets = dict.fromkeys(validation, float(totals["total_system_cost"].min()))
    results = budget_accuracy(
        pd.concat([summary, totals], ignore_index=True),
        pd.concat([traj, base], ignore_index=True),
        fixed_budgets=budgets,
    )
    reuse = results[
        (results["scenario"] == "alpha=0.30") & ~results["method"].isin(VALIDATION_METHODS)
    ]
    return pd.concat(
        [results, *[reuse.assign(scenario=s) for s in sorted(validation)]], ignore_index=True
    )


def robustness_report(sheets, cfg, scenarios):
    table, summary, traj = sheets["summary_table"], sheets["summary"], sheets["trajectory"]
    if cfg["dataset"] == "CIFAR10":
        scores = cifar_budgets(summary, traj, cfg)
        budget_table = table2_sheet(scores, "acc_str", scenarios)
        budget_table.insert(
            1, "budget", budget_table["scenario"].map(scores.groupby("scenario")["budget"].first())
        )
        sheets["noisy_control"] = noisy_control_sheet(summary, traj)
    else:
        budget_table = table2_sheet(budget_accuracy(summary, traj), "acc_str", scenarios)
        sheets["noisy_sweep"] = noisy_sweep_sheet(summary, scenarios, cfg)
    sheets["table2_budget"] = budget_table
    sheets["table2"] = table2_sheet(table, "final_acc_str", scenarios)
    sheets["table2_cost"] = table2_sheet(table, "cost_to_target_str", scenarios)


def noisy_control_sheet(summary, traj):
    methods = ["FedBGT-Lite", CONTROL]
    sub = summary[(summary["scenario"] == "noisy-clients") & summary["method"].isin(methods)]
    traj = traj[(traj["scenario"] == "noisy-clients") & traj["method"].isin(methods)]
    sub = sub.merge(traj[["method", "seed"]].drop_duplicates(), on=["method", "seed"], how="inner")
    sub = sub[sub.groupby("seed")["method"].transform("nunique") == 2]
    if sub.empty:
        return pd.DataFrame()
    budget = float(sub["total_system_cost"].min())
    rows = []
    for seed in sorted(sub["seed"].unique()):
        row = {"seed": seed, "budget": budget}
        for key, method in [("lite", "FedBGT-Lite"), ("ctrl", CONTROL)]:
            run = traj[(traj["method"] == method) & (traj["seed"] == seed)]
            res = sub[(sub["method"] == method) & (sub["seed"] == seed)]
            if run.empty or res.empty:
                break
            acc = accuracy_at_budget(run, budget)
            if not np.isfinite(acc):
                print(f"Warning: noisy pair for seed {seed} does not cover budget {budget:.1f}.")
                break
            row[f"share_{key}_pct"] = 100.0 * float(res["noisy_selection_share"].iloc[0])
            row[f"acc_{key}_pct"] = 100.0 * float(acc)
        else:
            row["reduction_pp"] = row["share_ctrl_pct"] - row["share_lite_pct"]
            row["gain_pp"] = row["acc_lite_pct"] - row["acc_ctrl_pct"]
            rows.append(row)
    out = pd.DataFrame(rows)
    if len(out) > 0:
        mean = out.mean(numeric_only=True).to_dict()
        mean["seed"] = "mean"
        out = pd.concat([out, pd.DataFrame([mean])], ignore_index=True)
    return out


def noisy_sweep_sheet(summary, scenarios, cfg):
    rows = []
    for s in scenarios:
        sub = summary[summary["scenario"] == s["scenario"]]
        runs = [sub[sub["method"] == m].set_index("seed") for m in [LITE, CONTROL]]
        if s.get("noisy_client_frac", 0.0) == 0.0 or any(r.empty for r in runs):
            continue
        row = {
            "scenario": s["scenario"],
            "lambda_Omega": s.get("lambda_Omega", cfg["lambda_Omega"]),
        }
        for key, r in zip(["lite", "ctrl"], runs):
            row[f"noisy_share_{key}_pct"] = 100.0 * r["noisy_selection_share"].mean()
            row[f"noisy_share_{key}_std"] = 100.0 * r["noisy_selection_share"].std()
            row[f"final_noisy_mass_{key}_pct"] = 100.0 * r["final_noisy_p_mass"].mean()
            row[f"final_acc_{key}_pct"] = 100.0 * r["final_test_acc"].mean()
            row[f"cost_to_target_{key}"] = r["cost_to_target"].mean()
        gap = 100.0 * (runs[1]["noisy_selection_share"] - runs[0]["noisy_selection_share"]).dropna()
        row.update(
            reduction_pp=gap.mean(),
            reduction_pp_std=gap.std(),
            seeds_reduced=int((gap > 0).sum()),
            num_seeds=len(gap),
        )
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("lambda_Omega", ascending=False, ignore_index=True)


def scenario_config(scenarios, cfg):
    fields = ["alpha_dir", "min_client_size", "cost_model", "comp_dominated_scale"]
    return pd.DataFrame(
        [
            {"scenario": case["scenario"], **{k: case.get(k, cfg[k]) for k in fields}}
            for case in scenarios
        ]
    )


def add_budget(table, scenario, budget, values):
    mask = table["scenario"] == scenario if "scenario" in table else table.index == 0
    table.loc[mask, "budget"] = budget
    if values.notna().all():
        table.loc[mask, "acc_at_budget_mean_pct"] = values.mean()
        table.loc[mask, "acc_at_budget_std_pct"] = values.std()


def memory_report(sheets, cfg, scenarios):
    if cfg["dataset"] == "MNIST":
        source = reference(cfg, "exp1_accuracy_system_cost_MNIST.xlsx")
        methods = COMPARISONS
    else:
        source = reference(cfg, "exp4_robustness_CIFAR10_complete.xlsx")
        methods = BASE_METHODS
        if len(scenarios) > 1:
            sheets["scenario_config"] = scenario_config(scenarios, cfg)
    rows = []
    for case in scenarios:
        name = case.get("scenario", "main")
        baseline = select_curves(source, name, methods, cfg["seeds"])
        runs = select_curves(sheets["trajectory"], name, [MEMORY], cfg["seeds"])
        if not baseline or not runs:
            continue
        budget = min(c[COST].iloc[-1] for c in baseline.values())
        for (_, seed), curve in runs.items():
            rows.append(
                {
                    "scenario": name,
                    "method": MEMORY,
                    "seed": seed,
                    "budget": budget,
                    "acc_pct": 100.0 * accuracy_at_budget(curve, budget),
                }
            )
    if not rows:
        return
    stats = pd.DataFrame(rows)
    if len(scenarios) == 1 and "scenario" in sheets["summary"]:
        cols = ["scenario", "seed", "method", "noisy_selection_share", "final_noisy_p_mass"]
        stats = sheets["summary"][cols].merge(stats, on=["scenario", "method", "seed"])
    sheets["budget_by_seed"] = stats
    for name, part in stats.groupby("scenario"):
        add_budget(sheets["summary_table"], name, part["budget"].iloc[0], part["acc_pct"])


def feedback_report(sheets, cfg, scenarios):
    sheets["scenario_config"] = scenario_config(scenarios, cfg)
    original = reference(cfg, "exp4_robustness_CIFAR10_complete.xlsx")
    memory = reference(cfg, "exp4_cost_only_memory_CIFAR10.xlsx")
    refs, runs = {}, {}
    for case in scenarios:
        name = case["scenario"]
        main = select_curves(original, name, BASE_METHODS, cfg["seeds"])
        stored = select_curves(memory, name, [MEMORY], cfg["seeds"])
        controls = select_curves(sheets["trajectory"], name, [CONTROL], cfg["seeds"])
        if main and stored and controls:
            refs[name] = {**main, **stored}
            runs.update({(name, seed): curve for (_, seed), curve in controls.items()})
    paired = paired_results(cfg, refs, runs)
    if not paired.empty:
        sheets["paired_by_seed"] = paired
        for name, part in paired.groupby("scenario"):
            add_budget(
                sheets["summary_table"], name, part["budget"].iloc[0], part["no_feedback_pct"]
            )


def paired_results(cfg, refs, runs):
    records = []
    for name, original in refs.items():
        if any((name, s) not in runs for s in cfg["seeds"]):
            continue
        curves = dict(original)
        curves.update({(CONTROL, s): runs[name, s] for s in cfg["seeds"]})
        old_budget = min(c[COST].iloc[-1] for c in original.values())
        lo = max(c[COST].iloc[0] for c in curves.values())
        hi = min(c[COST].iloc[-1] for c in curves.values())
        if hi <= lo:
            print(f"{name}: no overlapping cost interval. Skipping paired results.")
            continue
        for seed in cfg["seeds"]:
            row = dict(
                scenario=name, seed=seed, table2_budget=old_budget, interval_start=lo, budget=hi
            )
            for key, method in [("lite", LITE), ("no_feedback", CONTROL), ("cost_memory", MEMORY)]:
                curve = curves[method, seed]
                row[key + "_pct"] = 100.0 * accuracy_at_budget(curve, hi)
                row[key + "_avg_pct"] = mean_accuracy(curve, lo, hi)
            for suffix in ("", "_avg"):
                for left, right in [
                    ("lite", "no_feedback"),
                    ("no_feedback", "cost_memory"),
                    ("lite", "cost_memory"),
                ]:
                    row[left + "_minus_" + right + suffix + "_pp"] = (
                        row[left + suffix + "_pct"] - row[right + suffix + "_pct"]
                    )
            records.append(row)
    return pd.DataFrame(records)
