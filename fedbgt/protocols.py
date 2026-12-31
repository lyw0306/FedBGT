"""Methods and client populations used in the image experiments."""

COMPARISONS = {
    "Uniform": {"rule": "uniform"},
    "Cost-only": {"rule": "cost"},
    "PoC-type": {"rule": "poc"},
    "Oort-type": {"rule": "oort"},
    "DELTA": {"rule": "delta"},
    "HiCS-FL": {"rule": "hics"},
    "Val-Oort": {"rule": "valoort"},
    "FedBGT-Lite": {"rule": "lite"},
    "FedBGT-Lite-VR": {"rule": "lite", "beta_mult": 0.1},
}

ABLATIONS = {
    "FedBGT-Lite": {"rule": "lite"},
    "FedBGT-Lite-VR": {"rule": "lite", "beta_mult": 0.1},
    "w/o Influence": {"rule": "lite", "feedback": "local_loss"},
    "w/o Memory": {"rule": "lite", "use_memory": False},
    "Fixed Resource": {"rule": "lite", "update_resource": False},
}

BETA_MULTIPLIERS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
VARIANCE_SWEEP = {f"VR-beta-{b:g}": {"rule": "lite", "beta_mult": b} for b in BETA_MULTIPLIERS}

LITE = "FedBGT-Lite"
CONTROL = "FedBGT-Lite (no feedback)"
MEMORY = "Cost-only + Memory"
ZERO_FEEDBACK = {CONTROL: {"rule": "lite", "feedback": "none"}}
COST_MEMORY = {MEMORY: {"rule": "cost", "use_memory": True}}
VALIDATION_METHODS = ["Val-Oort", LITE, "FedBGT-Lite-VR"]
BASE_METHODS = ["Cost-only", "Oort-type", "HiCS-FL", *VALIDATION_METHODS]
ROBUSTNESS = {**{m: COMPARISONS[m] for m in BASE_METHODS}, **ZERO_FEEDBACK}


def robustness_cases(dataset):
    high, low = {"CIFAR10": (0.50, 0.20), "MNIST": (0.30, 0.10)}[dataset]
    cases = [
        {"scenario": f"alpha={high:.2f}", "alpha_dir": high, "methods": BASE_METHODS},
        {
            "scenario": f"alpha={low:.2f}",
            "alpha_dir": low,
            "min_client_size": 5,
            "methods": BASE_METHODS,
        },
        {"scenario": "comp-dominated", "cost_model": "comp_dominated", "methods": BASE_METHODS},
        {"scenario": "val-size-1%", "val_ratio": 0.01, "methods": VALIDATION_METHODS},
        {
            "scenario": "label-skewed-val",
            "val_ratio": 0.01,
            "val_label_skew_alpha": 0.5,
            "methods": VALIDATION_METHODS,
        },
        {"scenario": "noisy-clients", "noisy_client_frac": 0.3},
    ]
    if dataset == "MNIST":
        cases.extend(
            {
                "scenario": f"noisy-clients, lambda_Omega={lam}",
                "noisy_client_frac": 0.3,
                "lambda_Omega": lam,
                "methods": [LITE, CONTROL],
            }
            for lam in [1.0, 0.2, 0.1, 0.05]
        )
    return cases


def control_cases(*names):
    """Reuse the CIFAR-10 splits and cost settings with a different method."""
    cases = {case["scenario"]: case for case in robustness_cases("CIFAR10")}
    return [{k: v for k, v in cases[name].items() if k != "methods"} for name in names]
