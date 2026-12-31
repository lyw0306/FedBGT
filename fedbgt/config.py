"""Training settings shared across the image classification experiments."""

import os
import sys
from copy import deepcopy
from pathlib import Path

# On Windows, Conda's MKL and PyTorch can each load a copy of Intel OpenMP.
if sys.platform == "win32" and (Path(sys.prefix) / "Library/bin/libiomp5md.dll").is_file():
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

ROOT = Path(__file__).resolve().parents[1]

COMMON = {
    "seeds": [0, 1, 2],
    "save_diagnostics": False,
    "download_data": True,
    "val_pool_ratio": 0.1,
    "val_ratio": 0.1,
    "val_label_skew_alpha": None,
    "noisy_client_frac": 0.0,
    "label_noise_rate": 0.6,
    "train_eval_size": 2000,
    "num_clients": 50,
    "min_client_size": 10,
    "batch_size": 64,
    "aggregation": "equal",
    "lr_schedule": "warmup_cosine",
    "momentum": 0.9,
    "grad_clip": 10.0,
    "server_lr": 1.0,
    "resource_total": 50.0,
    "resource_min": 0.2,
    "resource_max": 3.0,
    "cost_model": "latency",
    "comp_dominated_scale": 4.0,
    "cpu_freq_ghz_median": 1.0,
    "cpu_freq_lognormal_sigma": 0.4,
    "bits_per_param": 32,
    "channel_shadowing_db": 6.0,
    "cost_entropy_corr_compute": 0.6,
    "cost_entropy_corr_channel": 0.6,
    "profile_seed": 12345,
    "p_min": 0.01,
    "p_max": 0.3,
    "nu": 0.2,
    "resource_lr": 0.05,
    "lite_lambda": 100.0,
    "lite_feedback_m": 64,
    "lite_baseline": True,
    "lite_init": "cost_fair",
    "v_ema_momentum": 0.9,
    "v_floor_ratio": 0.01,
    "lite_downlink_ratio": 0.2,
    "server_time_lite": 0.0,
    "server_time_valoort": 0.0,
    "lite_memory": True,
    "memory_mix": 0.2,
    "memory_warmup_rounds": 10,
    "memory_ramp_rounds": 20,
    "loss_ema_momentum": 0.9,
    "cost_policy_temp": 0.8,
    "loss_policy_temp": 0.8,
    "oort_loss_weight": 1.0,
    "oort_cost_weight": 0.45,
    "valoort_val_weight": 1.0,
    "valoort_cost_weight": 0.45,
    "valoort_ema_momentum": 0.8,
    "delta_alpha_div": 1.0,
    "delta_alpha_var": 1.0,
    "hics_num_clusters": 10,
    "hics_gamma0": 5.0,
    "hics_gamma_decay": 0.98,
    "hics_bias_temp": 1.0,
}

MNIST = {
    "print_every": 10,
    "train_cap": 25000,
    "test_cap": 5000,
    "augment": False,
    "eval_batch_size": 1000,
    "alpha_dir": 0.15,
    "rounds": 150,
    "participation_budget": 6,
    "local_steps": 6,
    "client_lr": 0.025,
    "lr_warmup_rounds": 5,
    "lr_min_ratio": 1.0,
    "nesterov": False,
    "weight_decay": 0.0,
    "amp_bf16": False,
    "eval_every": 1,
    "cycles_per_sample": 10000000.0,
    "snr_ref_db_median": 15.0,
    "lambda_C": 1.0,
    "lambda_Omega": 0.5,
    "policy_lr": 0.1,
    "lite_tau": 0.15,
    "target_acc": 0.95,
    "extra_target_accs": [0.9, 0.97],
}

CIFAR10 = {
    "print_every": 20,
    "train_cap": None,
    "test_cap": None,
    "augment": True,
    "eval_batch_size": 500,
    "alpha_dir": 0.3,
    "rounds": 600,
    "participation_budget": 10,
    "local_steps": 15,
    "client_lr": 0.05,
    "lr_warmup_rounds": 10,
    "lr_min_ratio": 0.04,
    "nesterov": True,
    "weight_decay": 0.0003,
    "amp_bf16": True,
    "eval_every": 5,
    "cycles_per_sample": 2000000.0,
    "snr_ref_db_median": 12.0,
    "lambda_C": 2.0,
    "lambda_Omega": 1.5,
    "policy_lr": 0.02,
    "lite_tau": 0.75,
    "target_acc": 0.6,
    "extra_target_accs": [0.55, 0.62],
}


def training_config(dataset, excel_name, **overrides):
    import torch

    defaults = {"MNIST": MNIST, "CIFAR10": CIFAR10}[dataset]
    return {
        **deepcopy(COMMON),
        **deepcopy(defaults),
        "dataset": dataset,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "data_dir": str(ROOT / "data"),
        "result_dir": str(ROOT / "results"),
        "excel_name": excel_name,
        **overrides,
    }
