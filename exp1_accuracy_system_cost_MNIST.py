"""Accuracy and system cost on MNIST."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import COMPARISONS
from fedbgt.workbook import options

CFG = training_config("MNIST", "exp1_accuracy_system_cost_MNIST.xlsx")


def main(argv=None):
    return run_experiment(options(CFG, argv), COMPARISONS)


if __name__ == "__main__":
    main()
