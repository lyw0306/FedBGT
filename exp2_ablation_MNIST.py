"""Influence, memory and resource ablations on MNIST."""

from fedbgt.config import training_config
from fedbgt.experiment import run_experiment
from fedbgt.protocols import ABLATIONS
from fedbgt.workbook import options

CFG = training_config("MNIST", "exp2_ablation_MNIST.xlsx")


def main(argv=None):
    return run_experiment(options(CFG, argv), ABLATIONS)


if __name__ == "__main__":
    main()
