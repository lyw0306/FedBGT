"""Variance regularization sweep on MNIST."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import VARIANCE_SWEEP
from fedbgt.workbook import options

CFG = training_config(
    "MNIST",
    "exp3_variance_regularization_MNIST.xlsx",
    train_cap=30000,
    alpha_dir=0.08,
    min_client_size=5,
    rounds=160,
    participation_budget=3,
    local_steps=10,
    client_lr=0.02,
    eval_every=2,
    p_min=0.001,
    lite_tau=0.2,
    target_acc=0.9,
    extra_target_accs=[],
)


def main(argv=None):
    return run_experiment(options(CFG, argv), VARIANCE_SWEEP)


if __name__ == "__main__":
    main()
