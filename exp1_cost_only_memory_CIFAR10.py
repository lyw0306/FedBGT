"""Cost-only scheduling with stored updates on CIFAR-10."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import COST_MEMORY
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp1_cost_only_memory_CIFAR10.xlsx")


def main(argv=None):
    return run_experiment(options(CFG, argv), COST_MEMORY)


if __name__ == "__main__":
    main()
