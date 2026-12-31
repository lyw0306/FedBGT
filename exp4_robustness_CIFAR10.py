"""Client heterogeneity, validation splits and label noise on CIFAR-10."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import ROBUSTNESS, robustness_cases
from fedbgt.reports import robustness_report
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp4_robustness_CIFAR10_complete.xlsx")
SCENARIOS = robustness_cases("CIFAR10")


def main(argv=None):
    return run_experiment(options(CFG, argv), ROBUSTNESS, SCENARIOS, report=robustness_report)


if __name__ == "__main__":
    main()
