"""FedBGT and FedBGT-VR on regularized multinomial logistic regression."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
from fedbgt.logistic import ClientCostProfile, load_mnist_arrays, prepare_data
from fedbgt.sampling import uniform_resource
from fedbgt.tracking import (
    build_memory_sheets,
    build_plane_and_mc_rows,
    build_response_rows,
    run_direction_error_experiment,
    run_memory_tracking_experiment,
    run_policy_learning,
)
from fedbgt.workbook import Workbook, options

ROOT = Path(__file__).resolve().parent

RUN_MODE = "full"

CFG = {
    "run_mode": RUN_MODE,
    "seeds": [0, 1, 2],
    "data_dir": str(ROOT / "data"),
    "result_dir": str(ROOT / "results"),
    "excel_name": "exp0_theory_validation_MNIST.xlsx",
    "download_data": True,
    "train_cap": 30000,
    "test_cap": None,
    "val_ratio": 0.10,
    "num_clients": 50,
    "alpha_dir": 0.15,
    "min_client_size": 10,
    "participation_budget": 6,
    "p_min": 0.01,
    "p_max": 0.30,
    "rho": 1e-3,
    "lambda_C": 0.005,
    "lambda_Omega": 0.2,
    "nu": 0.2,
    "resource_total": 50.0,
    "resource_min": 0.20,
    "resource_max": 3.00,
    "samples_per_round": 384,
    "cycles_per_sample": 1.0e7,
    "cpu_freq_ghz_median": 1.0,
    "cpu_freq_lognormal_sigma": 0.40,
    "payload_mbits": 14.56,
    "snr_ref_db_median": 15.0,
    "channel_shadowing_db": 6.0,
    "cost_entropy_corr_compute": 0.60,
    "cost_entropy_corr_channel": 0.60,
    "profile_seed": 12345,
    "penalty_lambda": 10.0,
    "inner_rounds_T": 20,
    "grad_batch_b": 32,
    "feedback_batch_m": 32,
    "gamma_z": 0.2,
    "gamma_y_times_lambda": 0.2,
    "policy_lr": 0.05,
    "resource_lr": 5.0,
    "outer_iters_K": 300,
    "exact_eval_every": 10,
    "vr_beta_mult": 1.0,
    "v_ema_momentum": 0.90,
    "v_floor_ratio": 1e-2,
    # Estimate the variance weights during the first 20 policy updates.
    "v_freeze_after": 20,
    "fig_a_lambda_grid": [1, 3, 10, 30, 100, 300],
    "fig_a_repeats": 20,
    "fig_a_tracker_init": "targets",
    "fig_a_independent_batches": True,
    "lite_lambda": 1e4,
    "lite_tau": None,
    # The response-rule comparison uses the 16-draw run.
    "fig_c_fedbgt_run": "FedBGT (A=16)",
    "lbfgs_gtol": 1e-9,
    "lbfgs_maxiter": 5000,
    "cg_rtol": 1e-8,
    "cg_maxiter": 5000,
    "mc_samples": 100000,
    "mc_snapshot_every": 50,
    "cost_policy_temp": 0.80,
    "fig_e_gamma_grid": [0.025, 0.05, 0.1, 0.2, 0.4],
    "fig_e_theta_grid": [0.0, 0.2, 0.5, 0.8],
    "fig_e_horizon": 80.0,
    "fig_e_avg_fraction": 0.5,
}

POLICY_RUNS = [
    {"name": "FedBGT (A=1)", "trials": 1, "vr": False},
    {"name": "FedBGT (A=4)", "trials": 4, "vr": False},
    {"name": "FedBGT (A=16)", "trials": 16, "vr": False},
    {"name": "FedBGT-VR (A=1)", "trials": 1, "vr": True},
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def build_sheets(rows):
    if "fig2a_direction_error" not in rows:
        return build_memory_sheets(rows["fig2e_memory"])
    df_a = pd.DataFrame(rows["fig2a_direction_error"])
    summary_a = df_a.groupby(["method", "lambda"], dropna=False, as_index=False).agg(
        mean=("rel_error", "mean"),
        std=("rel_error", "std"),
        rms=("rel_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        count=("rel_error", "count"),
    )
    df_b = pd.DataFrame(rows["fig2b_stationarity"])
    mean_b = (
        df_b.groupby(["method", "k"], sort=False)
        .agg(
            num_seeds=("seed", "nunique"),
            grad_map_norm_own_mean=("grad_map_norm_own", "mean"),
            grad_map_norm_own_std=("grad_map_norm_own", "std"),
            grad_map_norm_phi_mean=("grad_map_norm_phi", "mean"),
            grad_map_norm_phi_std=("grad_map_norm_phi", "std"),
            phi_mean=("phi", "mean"),
            phi_std=("phi", "std"),
        )
        .reset_index()
        .fillna(0.0)
    )
    return {
        "fig2a_direction_error": df_a,
        "fig2a_summary": summary_a,
        "fig2b_stationarity": df_b,
        "fig2b_mean_std": mean_b,
        "fig2c_response": pd.DataFrame(rows["fig2c_response"]),
        "fig2c_direction": pd.DataFrame(rows["fig2c_direction"]),
        "fig2d_plane": pd.DataFrame(rows["fig2d_plane"]),
        "fig2d_line": pd.DataFrame(rows["fig2d_line"]),
        "mc_cost_bound": pd.DataFrame(rows["mc_cost_bound"]),
        "final_policy": pd.DataFrame(rows["final_policy"]),
        "client_profile": pd.DataFrame(rows["client_profile"]),
        **build_memory_sheets(rows["fig2e_memory"]),
    }


def run_seed(seed, cfg, raw_arrays, rows):
    set_seed(seed)
    data = prepare_data(cfg, raw_arrays)
    if cfg["run_mode"] == "memory_only":
        rows["fig2e_memory"].extend(run_memory_tracking_experiment(seed, data, cfg))
        return

    profile = ClientCostProfile(cfg, data["n_i"], data["label_entropy"])
    c0 = profile.client_cost(uniform_resource(cfg))
    print(
        f"Client costs at the uniform resource vector: min={c0.min():.2f}, "
        f"median={np.median(c0):.2f}, max={c0.max():.2f} (seconds)"
    )

    for i in range(cfg["num_clients"]):
        rows["client_profile"].append(
            {
                "seed": seed,
                "client_id": i,
                "data_size": int(data["n_i"][i]),
                "label_entropy": float(data["label_entropy"][i]),
                "cpu_freq_ghz": float(profile.cpu_freq_ghz[i]),
                "snr_ref_db": float(10.0 * np.log10(profile.snr_ref[i])),
                "compute_time": float(profile.compute_time[i]),
                "comm_time_at_uniform_r": float(profile.comm_time(uniform_resource(cfg))[i]),
                "client_cost_at_uniform_r": float(c0[i]),
            }
        )

    a_rows, _ = run_direction_error_experiment(seed, data, profile, cfg)
    rows["fig2a_direction_error"].extend(a_rows)

    states = {}
    for run_id, spec in enumerate(POLICY_RUNS):
        run_rows, state = run_policy_learning(spec, run_id, seed, data, profile, cfg)
        rows["fig2b_stationarity"].extend(run_rows)
        states[spec["name"]] = state
        for i in range(cfg["num_clients"]):
            rows["final_policy"].append(
                {
                    "seed": seed,
                    "method": spec["name"],
                    "client_id": i,
                    "p_i": float(state["p"][i]),
                    "r_i": float(state["r"][i]),
                    "v_i": float(state["v"][i]),
                    "client_cost": float(profile.client_cost(state["r"])[i]),
                    "label_entropy": float(data["label_entropy"][i]),
                }
            )

    for method, run in [("FedBGT", cfg["fig_c_fedbgt_run"]), ("FedBGT-VR", "FedBGT-VR (A=1)")]:
        response, direction = build_response_rows(seed, method, states[run], data, profile, cfg)
        rows["fig2c_response"].extend(response)
        rows["fig2c_direction"].append(direction)

    plane, line, mc = build_plane_and_mc_rows(seed, states, profile, cfg)
    rows["fig2d_plane"].extend(plane)
    rows["fig2d_line"].extend(line)
    rows["mc_cost_bound"].extend(mc)

    rows["fig2e_memory"].extend(run_memory_tracking_experiment(seed, data, cfg))


def main(argv=None):
    cfg = options(CFG, argv)
    if cfg["run_mode"] == "memory_only":
        cfg["excel_name"] = "exp0_memory_only_MNIST.xlsx"
        names = ["fig2e_memory"]
    elif cfg["run_mode"] == "full":
        names = [
            "fig2a_direction_error",
            "fig2b_stationarity",
            "fig2c_response",
            "fig2c_direction",
            "fig2d_plane",
            "fig2d_line",
            "mc_cost_bound",
            "final_policy",
            "client_profile",
            "fig2e_memory",
        ]
    else:
        raise ValueError(f"Unknown run mode: {cfg['run_mode']}")

    book = Workbook(cfg, policies=POLICY_RUNS)
    saved = book.load(names)
    rows = {name: saved[name].to_dict("records") if saved else [] for name in names}
    done = {row["seed"] for row in rows["fig2e_memory"]}
    pending = [seed for seed in cfg["seeds"] if seed not in done]
    if not pending:
        print(f"All seeds completed in {book.path}")
        return book.path
    raw = load_mnist_arrays(cfg)
    for seed in pending:
        print(f"MNIST, seed {seed}")
        run_seed(seed, cfg, raw, rows)
        book.save(build_sheets(rows))
        print(f"Saved {book.path}")
    return book.path


if __name__ == "__main__":
    main()
