"""Client heterogeneity, validation splits and label noise on MNIST."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import ROBUSTNESS, robustness_cases
from fedbgt.reports import robustness_report
from fedbgt.workbook import options

CFG = training_config("MNIST", "exp4_robustness_MNIST_complete.xlsx")
SCENARIOS = robustness_cases("MNIST")


def main(argv=None):
    return run_experiment(options(CFG, argv), ROBUSTNESS, SCENARIOS, report=robustness_report)


if __name__ == "__main__":
    main()
