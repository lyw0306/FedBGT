"""Influence, memory and resource ablations on CIFAR-10."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import ABLATIONS
from fedbgt.workbook import options

CFG = training_config("CIFAR10", "exp2_ablation_CIFAR10.xlsx")


def main(argv=None):
    return run_experiment(options(CFG, argv), ABLATIONS)


if __name__ == "__main__":
    main()
