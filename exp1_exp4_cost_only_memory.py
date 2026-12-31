"""Cost-only with stored updates for MNIST and three clean CIFAR-10 settings."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import COST_MEMORY, control_cases
from fedbgt.reports import memory_report
from fedbgt.workbook import options

MNIST = training_config("MNIST", "exp1_cost_only_memory_MNIST.xlsx")
CIFAR10 = training_config("CIFAR10", "exp4_cost_only_memory_CIFAR10.xlsx")
SCENARIOS = control_cases("alpha=0.20", "comp-dominated", "alpha=0.50")


def main(argv=None):
    mnist_path = run_experiment(options(MNIST, argv), COST_MEMORY, report=memory_report)
    cifar_path = run_experiment(
        options(CIFAR10, argv), COST_MEMORY, SCENARIOS, report=memory_report
    )
    return mnist_path, cifar_path


if __name__ == "__main__":
    main()
