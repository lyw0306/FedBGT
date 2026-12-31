"""Cost-only scheduling with stored updates on CIFAR-10 with label noise."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import COST_MEMORY, control_cases
from fedbgt.reports import memory_report
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp4_cost_only_memory_noisy_CIFAR10.xlsx")
SCENARIOS = control_cases("noisy-clients")


def main(argv=None):
    return run_experiment(options(CFG, argv), COST_MEMORY, SCENARIOS, report=memory_report)


if __name__ == "__main__":
    main()
