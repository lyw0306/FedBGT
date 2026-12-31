"""Compute Tables I and II or the cost–variance comparison from the experiment workbooks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fedbgt.metrics import accuracy_at_budget, interval_mean, mean_accuracy
from fedbgt.protocols import BASE_METHODS, COMPARISONS, CONTROL, LITE, MEMORY, VALIDATION_METHODS

COST = "cumulative_system_cost"
DEFAULT_CASE = "alpha=0.30"
VALIDATION_CASES = ("val-size-1%", "label-skewed-val")


def read_curves(folder, names, default="main"):
    curves = {}
    for name in names:
        path = folder / f"{name}.xlsx"
        sheets = pd.read_excel(path, sheet_name=["trajectory", "config"])
        config = dict(sheets["config"][["key", "value"]].values)
        rounds, interval = int(config["rounds"]), int(config["eval_every"])
        expected = sorted({1, rounds, *range(interval, rounds + 1, interval)})
        data = sheets["trajectory"]
        if "scenario" not in data:
            data["scenario"] = default
        for key, curve in data.groupby(["scenario", "method", "seed"]):
            curve = curve.sort_values("round")
            if key in curves:
                raise ValueError(f"Duplicate run {key} in {path.name}")
            if (
                curve["round"].tolist() != expected
                or not curve["test_acc"].between(0, 1).all()
                or not np.isfinite(curve[COST]).all()
                or not (np.diff(curve[COST]) > 0).all()
            ):
                raise ValueError(f"Invalid trajectory for {key} in {path.name}")
            curves[key] = curve
    return curves


def select(curves, case, methods):
    runs = {}
    for method in methods:
        source = case
        if case in VALIDATION_CASES and method not in VALIDATION_METHODS:
            source = DEFAULT_CASE
        for seed in (0, 1, 2):
            key = source, method, seed
            if key not in curves:
                raise ValueError(f"Missing run for {source}, {method}, seed {seed}")
            runs[method, seed] = curves[key]
    return runs


def common_interval(runs):
    lo = max(curve[COST].iloc[0] for curve in runs.values())
    hi = min(curve[COST].iloc[-1] for curve in runs.values())
    if lo >= hi:
        raise ValueError("The runs have no common cost interval.")
    return lo, hi


def describe(values, decimals=2):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("A run does not cover the requested budget.")
    return f"{values.mean():.{decimals}f} ± {values.std(ddof=1):.{decimals}f}"


def table_one(folder, dataset):
    curves = read_curves(
        folder, [f"exp1_accuracy_system_cost_{dataset}", f"exp1_cost_only_memory_{dataset}"]
    )
    methods = list(COMPARISONS)
    methods.insert(2, MEMORY)
    target = {"MNIST": 0.95, "CIFAR10": 0.60}[dataset]
    runs = select(curves, "main", methods)
    _, budget = common_interval(runs)
    rows = []
    for method in methods:
        group = [runs[method, seed] for seed in (0, 1, 2)]
        hits = [run.loc[run["test_acc"] >= target, COST] for run in group]
        costs = [hit.iloc[0] for hit in hits if not hit.empty]
        rows.append(
            {
                "Method": method,
                f"Cost to {target:.0%}": (
                    describe(costs, 1) if len(costs) == 3 else f"{len(costs)}/3 reached"
                ),
                f"Acc. at {budget:.1f} s": describe(
                    [100 * accuracy_at_budget(c, budget) for c in group]
                ),
                "Final acc.": describe([100 * c["test_acc"].iloc[-1] for c in group]),
            }
        )
    return pd.DataFrame(rows)


def table_two(folder):
    curves = read_curves(
        folder,
        [
            "exp1_accuracy_system_cost_CIFAR10",
            "exp1_cost_only_memory_CIFAR10",
            "exp1_no_feedback_CIFAR10",
            "exp4_robustness_CIFAR10_complete",
            "exp4_cost_only_memory_CIFAR10",
            "exp4_cost_only_memory_noisy_CIFAR10",
            "exp4_feedback_control_CIFAR10",
        ],
        default=DEFAULT_CASE,
    )
    methods = [BASE_METHODS[0], MEMORY, *BASE_METHODS[1:]]
    cases = [
        "alpha=0.50",
        DEFAULT_CASE,
        "alpha=0.20",
        "comp-dominated",
        *VALIDATION_CASES,
        "noisy-clients",
    ]
    rows_a, rows_b = [], []
    # Keep the cost fixed when changing only the validation set.
    _, reference = common_interval(select(curves, DEFAULT_CASE, methods))
    for case in cases:
        runs = select(curves, case, methods)
        budget = reference if case in VALIDATION_CASES else common_interval(runs)[1]
        row = {"Setting": case, "B (s)": round(budget, 1)}
        for method in methods:
            row[method] = describe(
                [100 * accuracy_at_budget(runs[method, s], budget) for s in (0, 1, 2)]
            )
        rows_a.append(row)

    # Recompute the interval for the three methods in panel (b).
    for case in [DEFAULT_CASE, "alpha=0.20", "comp-dominated", "noisy-clients"]:
        runs = select(curves, case, [MEMORY, CONTROL, LITE])
        lo, hi = common_interval(runs)
        row = {"Setting": case, "B' (s)": round(hi, 1)}
        at, avg, loss = {}, {}, {}
        for method in [MEMORY, CONTROL, LITE]:
            group = [runs[method, seed] for seed in (0, 1, 2)]
            at[method] = np.array([100 * accuracy_at_budget(c, hi) for c in group])
            avg[method] = np.array([mean_accuracy(c, lo, hi) for c in group])
            if method in (CONTROL, LITE):
                loss[method] = np.array([interval_mean(c, "val_loss", lo, hi) for c in group])
            row[method] = describe(at[method])
        row["Paired at B'"] = describe(at[LITE] - at[CONTROL])
        row["Paired interval avg."] = describe(avg[LITE] - avg[CONTROL])
        row["Paired avg. val. loss"] = describe(loss[LITE] - loss[CONTROL], 4)
        rows_b.append(row)
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def report_cost_variance(path):
    from fedbgt.bounds import cost_variance

    values = cost_variance(path, include_control=True)
    control = values.policy == "Min. proxy under cap"
    print(values.loc[~control].to_string(index=False, float_format="{:.8f}".format))

    ref = values.loc[values.policy == "Cost-only"].set_index("seed")
    opt = values.loc[control].set_index("seed")
    comparison = pd.DataFrame({
        "Cost-only C_bar": ref.C_bar,
        "C_bar at min. V": opt.C_bar,
        "Cost-only V": ref.V,
        "Min. V": opt.V,
        "Reduction (%)": 100.0 * (1.0 - opt.V / ref.V),
    })
    print("\nMinimum proxy under the Cost-only cost cap (text accompanying Fig. 2(c))")
    print(comparison.to_string(float_format="{:.8f}".format))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--table", choices=["1", "2", "all"], default="all")
    output.add_argument(
        "--exp0", action="store_true", help="Report Fig. 2(c) and the Cost-only comparison"
    )
    args = parser.parse_args()
    if args.exp0:
        report_cost_variance(args.results_dir / "exp0_theory_validation_MNIST.xlsx")
        return
    if args.table in ("1", "all"):
        for dataset in ["MNIST", "CIFAR10"]:
            print(f"\nTable I ({dataset})")
            print(table_one(args.results_dir, dataset).to_string(index=False))
    if args.table in ("2", "all"):
        a, b = table_two(args.results_dir)
        print("\nTable II(a)")
        print(a.to_string(index=False))
        print("\nTable II(b), Lite minus zero influence (accuracy in pp, validation loss unscaled)")
        print(b.to_string(index=False))


if __name__ == "__main__":
    main()
