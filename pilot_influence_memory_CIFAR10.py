"""Exploratory comparison on a separate set of CIFAR-10 seeds."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.metrics import budget_accuracy, target_column
from fedbgt.workbook import options

PILOT = {
    "seeds": [10, 11, 12],
    "settings": [
        {
            "setting": "main",
            "noisy_client_frac": 0.0,
            "methods": [
                "Cost-only",
                "Cost-only+Memory",
                "FedBGT-Lite",
                "FedBGT-Lite (influence off)",
            ],
        },
        {
            "setting": "noisy-clients",
            "noisy_client_frac": 0.3,
            "methods": ["Cost-only", "FedBGT-Lite", "FedBGT-Lite (influence off)"],
        },
    ],
    "excel_name": "pilot_influence_memory_CIFAR10.xlsx",
}

SPECS = {
    "Cost-only": {"rule": "cost"},
    "Cost-only+Memory": {"rule": "cost", "use_memory": True},
    "FedBGT-Lite": {"rule": "lite"},
    "FedBGT-Lite (influence off)": {"rule": "lite", "feedback": "none"},
}

CFG = training_config("CIFAR10", PILOT["excel_name"], seeds=PILOT["seeds"], print_every=50)


def make_table(summary, traj, cfg):
    def std(v):
        return float(v.std()) if v.notna().sum() > 1 else 0.0

    def reach(v):
        return f"{int(v.notna().sum())}/{len(v)}"

    aggs = {
        "final_acc_pct": ("final_test_acc", lambda v: 100 * v.mean()),
        "final_acc_std": ("final_test_acc", lambda v: 100 * std(v)),
    }
    targets = sorted([cfg["target_acc"]] + list(cfg["extra_target_accs"]))
    for acc in targets:
        col = "cost_to_target" if acc == cfg["target_acc"] else target_column(acc)
        name = target_column(acc)
        aggs[name] = (col, "mean")
        aggs[name.replace("cost_to_", "reach_")] = (col, reach)
    aggs["total_cost"] = ("total_system_cost", "mean")
    aggs["noisy_selection_share"] = ("noisy_selection_share", "mean")
    table = summary.groupby(["setting", "method"], sort=False).agg(**aggs).reset_index()
    budget = budget_accuracy(summary, traj, group_col="setting")
    table = table.merge(
        budget[["setting", "method", "budget", "acc_mean_pct", "acc_std_pct"]].rename(
            columns={"acc_mean_pct": "acc_at_budget_pct", "acc_std_pct": "acc_at_budget_std"}
        ),
        on=["setting", "method"],
        how="left",
    )
    return table


def main(argv=None):
    return run_experiment(
        options(CFG, argv), SPECS, PILOT["settings"], report=make_table, tag_key="setting"
    )


if __name__ == "__main__":
    main()
