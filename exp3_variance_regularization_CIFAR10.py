"""Variance regularization sweep on CIFAR-10."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import VARIANCE_SWEEP
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp3_variance_regularization_CIFAR10.xlsx", p_min=0.001)


def main(argv=None):
    return run_experiment(options(CFG, argv), VARIANCE_SWEEP)


if __name__ == "__main__":
    main()
