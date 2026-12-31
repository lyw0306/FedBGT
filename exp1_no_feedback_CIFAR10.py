"""FedBGT-Lite with its influence term set to zero on CIFAR-10."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import ZERO_FEEDBACK
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp1_no_feedback_CIFAR10.xlsx")


def main(argv=None):
    return run_experiment(options(CFG, argv), ZERO_FEEDBACK)


if __name__ == "__main__":
    main()
