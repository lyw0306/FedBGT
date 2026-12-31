"""Matched zero-feedback controls under computation and data heterogeneity."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import ZERO_FEEDBACK, control_cases
from fedbgt.reports import feedback_report
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp4_feedback_control_CIFAR10.xlsx")
SCENARIOS = control_cases("comp-dominated", "alpha=0.20")


def main(argv=None):
    return run_experiment(options(CFG, argv), ZERO_FEEDBACK, SCENARIOS, report=feedback_report)


if __name__ == "__main__":
    main()
