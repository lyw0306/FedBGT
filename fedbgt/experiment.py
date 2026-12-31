"""Run each method on the same client split, initialization and cost profile."""

import numpy as np
import pandas as pd

from .data import init_device, load_dataset, prepare_seed
from .metrics import summary_table, trajectory_mean_std
from .server import run_one_method
from .workbook import Workbook

DIAGNOSTICS = ("final_policy", "round_client_log", "policy_history", "client_profile")


def completed_runs(saved, cfg, keys):
    if not saved:
        return set()

    summary = saved["summary"].set_index(keys)
    curves = saved["trajectory"].groupby(keys, sort=False)
    if not summary.index.is_unique or set(summary.index) != set(curves.groups):
        raise ValueError("Inconsistent run identifiers in summary and trajectory.")

    rounds = cfg["rounds"]
    expected = sorted({1, rounds, *range(cfg["eval_every"], rounds + 1, cfg["eval_every"])})
    for key, curve in curves:
        cost = curve["cumulative_system_cost"].to_numpy()
        acc = curve["test_acc"].to_numpy()
        if (
            curve["round"].tolist() != expected
            or not np.all(np.diff(cost) > 0)
            or not np.all((acc >= 0) & (acc <= 1))
            or not np.isclose(cost[-1], summary.at[key, "total_system_cost"])
            or not np.isclose(acc[-1], summary.at[key, "final_test_acc"])
        ):
            raise ValueError(f"Incomplete trajectory for {key}. Use a new results directory.")
    return set(summary.index)


def results(records, cfg, groups, scenarios, report):
    frames = {name: pd.concat(parts, ignore_index=True) for name, parts in records.items()}
    summary, traj = frames["summary"], frames["trajectory"]
    if groups[0] == "setting":
        return {"table": report(summary, traj, cfg), **frames}

    table = summary_table(summary, groups)
    if "VR-beta-0" in set(table["method"]):
        base = table.loc[table["method"] == "VR-beta-0", "cost_to_target_mean"].iloc[0]
        table["cost_reduction_vs_beta0_pct"] = 100.0 * (1.0 - table["cost_to_target_mean"] / base)
    if cfg["save_diagnostics"]:
        frames["trajectory_mean_std"] = trajectory_mean_std(traj, groups)
    sheets = {"summary_table": table, **frames}
    if report is not None:
        report(sheets, cfg, scenarios)
    return sheets


def run_experiment(cfg, methods, scenarios=None, report=None, tag_key="scenario"):
    scenarios = scenarios or [{}]
    groups = [tag_key, "method"] if tag_key in scenarios[0] else ["method"]
    book = Workbook(cfg, methods=methods, scenarios=scenarios)
    names = ["summary", "trajectory"]
    if cfg["save_diagnostics"]:
        names.extend(DIAGNOSTICS)
    saved = book.load(names)
    done = completed_runs(saved, cfg, [*groups, "seed"])
    records = {name: [saved[name]] if saved else [] for name in names}
    raw = None
    total = len(cfg["seeds"]) * sum(len(case.get("methods", methods)) for case in scenarios)
    completed = len(done)
    profiled = {(*key[:-2], key[-1]) for key in done}

    for case in scenarios:
        tag = {tag_key: case[tag_key]} if tag_key in case else {}
        overrides = {k: v for k, v in case.items() if k not in (tag_key, "methods")}
        current = {**cfg, **overrides}
        for seed in current["seeds"]:
            pending = [
                m for m in case.get("methods", methods) if (*tag.values(), m, seed) not in done
            ]
            if not pending:
                continue
            if raw is None:
                init_device(cfg)
                raw = load_dataset(cfg)
            print(f"{case.get(tag_key, cfg['dataset'])}, seed {seed}")
            setup = prepare_seed(current, seed, raw)
            if cfg["save_diagnostics"] and (*tag.values(), seed) not in profiled:
                records["client_profile"].append(setup["profile_df"].assign(**tag))

            for method in pending:
                spec = methods[method]
                row, curve, policy, clients, history = run_one_method(
                    method, spec, seed, current, setup, tag
                )
                if spec.get("feedback") == "none":
                    if not history[["q_infl_norm", "feedback_baseline"]].eq(0).all().all():
                        raise RuntimeError("Nonzero influence in the zero-feedback control.")
                    if len(methods) == 1 and tag:
                        row["max_abs_q_infl"] = history["q_infl_norm"].abs().max()
                records["summary"].append(pd.DataFrame([row]))
                records["trajectory"].append(curve)
                if cfg["save_diagnostics"]:
                    records["final_policy"].append(policy)
                    records["round_client_log"].append(clients)
                    records["policy_history"].append(history)
                completed += 1
                compute_report = completed == total or tag_key == "setting"
                sheets = results(
                    records, cfg, groups, scenarios, report if compute_report else None
                )
                book.save(sheets)
            del setup

    if raw is None:
        print(f"All runs completed in {book.path}")
        return book.path
    table = sheets.get("summary_table", sheets.get("table"))
    columns = [*groups, "num_seeds", "final_acc_str", "cost_to_target_str"]
    if tag_key == "setting":
        print(table.to_string(index=False))
    else:
        print(table[columns].to_string(index=False))
    print(f"Saved {book.path}")
    return book.path
