# FedBGT

Experiment code for *Influence-Guided Bilevel Policy Optimization for Resource-Constrained Federated Learning*.

The server learns how often to schedule each client and how to allocate bandwidth. We use regularized logistic regression on MNIST to compare FedBGT with an implicit hypergradient. The CNN and ResNet-20 experiments use FedBGT-Lite, which follows a single training trajectory.

## Setup

We tested the code with Python 3.12, NumPy 2.5.1 and PyTorch 2.9.0. For CUDA, install the matching PyTorch and torchvision builds for your GPU first. Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run on the CPU with synthetic data. They check the hypergradient, the cost–variance bound, dependent rounding, the matched controls, cost interpolation and recovery from an interrupted run.

For a first run on MNIST, use one seed and a separate output directory.

```bash
python exp1_accuracy_system_cost_MNIST.py --seeds 0 --results-dir results/trial
```

This runs all nine methods for 150 rounds. A CUDA GPU is recommended for CIFAR-10. The training scripts use CUDA when available and accept `--device cpu`. The logistic regression experiment uses NumPy and SciPy.

The scripts download MNIST and CIFAR-10 to `data/` as needed. To reuse a local copy, pass `--data-dir` with the directory containing `MNIST/raw/` or `cifar-10-batches-py/`.

## Experiments

| Experiment | MNIST | CIFAR-10 |
| --- | --- | --- |
| 0. Hypergradients, policy response and tracking | [Logistic regression](exp0_theory_validation_MNIST.py) | — |
| 1. Accuracy and system cost | [CNN](exp1_accuracy_system_cost_MNIST.py) | [ResNet-20](exp1_accuracy_system_cost_CIFAR10.py) |
| 2. Influence, memory and bandwidth | [Ablations](exp2_ablation_MNIST.py) | [Ablations](exp2_ablation_CIFAR10.py) |
| 3. Variance regularization | [Weight sweep](exp3_variance_regularization_MNIST.py) | [Weight sweep](exp3_variance_regularization_CIFAR10.py) |
| 4. Heterogeneity, validation sets and label noise | [Robustness](exp4_robustness_MNIST.py) | [Robustness](exp4_robustness_CIFAR10.py) |

The paper uses seeds 0, 1 and 2. Each seed fixes the split, initial model and client cost profile across methods. GPU kernels can introduce small run-to-run differences. The [CIFAR-10 pilot](pilot_influence_memory_CIFAR10.py) uses seeds 10, 11 and 12 and runs separately.

### Figure 2

```bash
python exp0_theory_validation_MNIST.py
python summarize.py --exp0
```

If you already have `exp0_theory_validation_MNIST.xlsx`, run only the second command. Use `--results-dir` to point it to the folder containing the workbook.

Figure 2(c) plots `log_V` against `C_bar` (seconds) for seed 0. [bounds.py](fedbgt/bounds.py) reads the FedBGT and FedBGT-VR participation probabilities for one feedback draw (`A=1`) from `final_policy`. All five policies use the final FedBGT-VR bandwidth allocation and second moments.

The two reference policies use the same participation budget and probability bounds as FedBGT, FedBGT-VR and Cost-only. **Min. proxy** (inverted triangle) minimizes the variance proxy alone. **Bound attained** (open diamond) minimizes the product in Proposition 1(ii) and lies on the line `log_V = log_Gamma - nu * C_bar`. In the paper, the open diamond is at `(17.6758, -1.0345)`.

The second part of `--exp0` holds the same bandwidth and weights fixed and minimizes the variance proxy under the cost cap set by Cost-only. This calculation uses the original participation budget and probability bounds. The cap is active for all three seeds. Relative to Cost-only, the minimum proxy is 42.05%, 40.78% and 49.24% lower for seeds 0, 1 and 2, respectively. This is an offline comparison described in the text. The figure shows the five policies above.

The `fig2d_*` sheets retain a separate FedBGT comparison with 16 draws and the unconstrained bound. The `fig2c_*` sheets contain the response and direction checks for panels (d) and (e). The `fig2e_*` sheets contain the memory experiment in panel (f).

### Tables I and II

Run the two main comparisons, the CIFAR-10 robustness study and the matched controls in this order.

```bash
python exp1_accuracy_system_cost_MNIST.py
python exp1_accuracy_system_cost_CIFAR10.py
python exp4_robustness_CIFAR10.py
python exp1_cost_only_memory_CIFAR10.py
python exp1_exp4_cost_only_memory.py
python exp1_no_feedback_CIFAR10.py
python exp4_cost_only_memory_noisy_CIFAR10.py
python exp4_feedback_control_CIFAR10.py
python summarize.py
```

`exp1_exp4_cost_only_memory.py` runs the MNIST control for Table I and three clean CIFAR-10 settings for Table II. The noisy-client zero-influence run is already part of Experiment 4. The final command reads the raw trajectories and prints both tables. Use `--table 1` or `--table 2` to print either table separately.

To separate the contribution of memory from that of feedback, we use three controls.

- **Cost-only + Memory** keeps the Cost-only schedule and adds stored client updates. It incurs no feedback cost.
- **Lite with zero influence** keeps the feedback evaluations, their modeled cost and the stored updates. Only the influence term is set to zero. The workbooks label this control `FedBGT-Lite (no feedback)`.
- **w/o Influence** in Experiment 2 uses a rescaled local loss in place of the influence score.

## Reading the results

Each experiment writes an Excel workbook to `results/`. In Experiments 1–4, `summary` contains one row per run, `trajectory` records the evaluations and `config` lists the settings. Each run uses one method, seed and scenario. Repeating a command resumes after the last completed run, or after the last completed seed for Experiment 0. Use a fresh `--results-dir` when changing settings and pass the same directory to `summarize.py`.

System cost is cumulative modeled straggler latency in seconds. We record the cost at the first evaluation that reaches the target. For accuracy at a common cost, we linearly interpolate each seed's curve at the smallest final cost in the comparison. The two validation-set variants in Table II(a) retain the default CIFAR-10 budget. We reuse the original runs for methods that do not query the validation set. Table II(b) recomputes the budget for its three methods. For each seed, we subtract the zero-influence run from Lite, then report the mean and sample standard deviation of the three differences. The last three columns give test accuracy at the common budget (percentage points), interval-average test accuracy (percentage points) and interval-average validation loss (unscaled). Interval averages integrate the linearly interpolated trajectory from the latest first evaluation to the earliest final evaluation and divide by the length of that interval.

## Implementation

[config.py](fedbgt/config.py) sets the training defaults. [protocols.py](fedbgt/protocols.py) lists the methods and scenario overrides. The MNIST variance sweep has its own training settings in the experiment script.

For the two-tracker algorithm, start with `run_policy_learning` in [tracking.py](fedbgt/tracking.py). For Lite, start with `run_one_method` in [server.py](fedbgt/server.py). The client computes both losses on the same examples in [client.py](fedbgt/client.py). The server centers the feedback using the previous baseline, updates the second moments and applies the policy step in [policy.py](fedbgt/policy.py).
