"""Accuracy and system cost on CIFAR-10."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import COMPARISONS
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp1_accuracy_system_cost_CIFAR10.xlsx")


def main(argv=None):
    return run_experiment(options(CFG, argv), COMPARISONS)


if __name__ == "__main__":
    main()
