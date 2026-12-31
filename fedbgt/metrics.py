"""Evaluation at target accuracy and at a common system cost."""

import numpy as np
import pandas as pd


def target_column(acc):
    return "cost_to_" + f"{100 * acc:g}".replace(".", "p") + "pct"


def summary_table(summary_df, group_cols):
    """Average hitting costs over successful seeds and report the number of hits."""

    def std(s):
        return float(s.std()) if s.notna().sum() > 1 else 0.0

    def cost_str(a, s):
        return "not reached" if np.isnan(a) else f"{a:.1f} ± {s:.1f}"

    grouped = summary_df.groupby(group_cols, sort=False)
    table = grouped.agg(
        num_seeds=("seed", "nunique"),
        final_acc_mean_pct=("final_test_acc", lambda s: 100.0 * s.mean()),
        final_acc_std_pct=("final_test_acc", lambda s: 100.0 * std(s)),
        cost_to_target_mean=("cost_to_target", "mean"),
        cost_to_target_std=("cost_to_target", std),
        seeds_reaching_target=("cost_to_target", lambda s: int(s.notna().sum())),
        total_cost_mean=("total_system_cost", "mean"),
        total_cost_std=("total_system_cost", std),
    ).reset_index()
    table["final_acc_str"] = [
        f"{a:.2f} ± {s:.2f}"
        for a, s in zip(table["final_acc_mean_pct"], table["final_acc_std_pct"])
    ]
    table["cost_to_target_str"] = [
        cost_str(a, s) for a, s in zip(table["cost_to_target_mean"], table["cost_to_target_std"])
    ]
    for col in [c for c in summary_df.columns if c.startswith("cost_to_") and c.endswith("pct")]:
        mean, sd = grouped[col].mean().to_numpy(), grouped[col].agg(std).to_numpy()
        table[col + "_mean"], table[col + "_std"] = mean, sd
        table[col + "_seeds"] = grouped[col].agg(lambda s: int(s.notna().sum())).to_numpy()
        table[col + "_str"] = [cost_str(a, s) for a, s in zip(mean, sd)]
    return table


def accuracy_at_budget(run, budget):
    """Interpolate within a run. An uncovered budget returns NaN."""
    run = run.sort_values("cumulative_system_cost")
    return np.interp(
        budget, run["cumulative_system_cost"], run["test_acc"], left=np.nan, right=np.nan
    )


def budget_accuracy(summary_df, traj_df, group_col="scenario", fixed_budgets=None):
    rows = []
    keys = [group_col, "method", "seed"]
    traj_df = traj_df.merge(summary_df[keys].drop_duplicates(), on=keys, how="inner")
    for key, sub in summary_df.groupby(group_col, sort=False):
        budget = (fixed_budgets or {}).get(key, float(sub["total_system_cost"].min()))
        traj = traj_df[traj_df[group_col] == key]
        for (method, seed), run in traj.groupby(["method", "seed"], sort=False):
            acc = accuracy_at_budget(run, budget)
            if not np.isfinite(acc):
                print(f"Warning: {key}, {method}, seed {seed} does not cover budget {budget:.1f}.")
                continue
            rows.append(
                {
                    group_col: key,
                    "method": method,
                    "seed": seed,
                    "budget": budget,
                    "acc_pct": 100.0 * acc,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[group_col, "method", "budget", "acc_mean_pct", "acc_std_pct", "acc_str"]
        )
    out = (
        pd.DataFrame(rows)
        .groupby([group_col, "method"], sort=False)
        .agg(
            budget=("budget", "first"),
            acc_mean_pct=("acc_pct", "mean"),
            acc_std_pct=("acc_pct", lambda v: float(v.std()) if len(v) > 1 else 0.0),
        )
        .reset_index()
    )
    out["acc_str"] = [f"{a:.2f} ± {s:.2f}" for a, s in zip(out["acc_mean_pct"], out["acc_std_pct"])]
    return out


def trajectory_mean_std(traj_df, group_cols):
    return (
        traj_df.groupby(group_cols + ["round"], sort=False)
        .agg(
            num_seeds=("seed", "nunique"),
            cost_mean=("cumulative_system_cost", "mean"),
            cost_std=("cumulative_system_cost", "std"),
            acc_mean=("test_acc", "mean"),
            acc_std=("test_acc", "std"),
            test_loss_mean=("test_loss", "mean"),
            val_loss_mean=("val_loss", "mean"),
        )
        .reset_index()
        .fillna({"cost_std": 0.0, "acc_std": 0.0})
    )


def interval_mean(curve, column, lo, hi):
    """Average a piecewise linear trajectory over a shared cost interval."""
    curve = curve.sort_values("cumulative_system_cost")
    x = curve["cumulative_system_cost"].to_numpy()
    if not (x.size and x[0] <= lo < hi <= x[-1]) or not (np.diff(x) > 0).all():
        raise ValueError("The trajectory must cover the interval with strictly increasing costs.")
    grid = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    y = np.interp(grid, x, curve[column].to_numpy())
    if not np.isfinite(y).all():
        raise ValueError(f"Nonfinite {column} on the common cost interval.")
    return float(np.trapezoid(y, grid) / (hi - lo))


def mean_accuracy(curve, lo, hi):
    """Return interval-average test accuracy in percent."""
    return 100.0 * interval_mean(curve, "test_acc", lo, hi)
