"""Two-tracker FedBGT and diagnostics for the strongly convex experiment."""

import time

import numpy as np
import pandas as pd

from .logistic import (
    client_losses,
    cost_surrogate,
    cost_surrogate_grads,
    effective_variance_weights,
    exact_hypergradient,
    fairness_grad,
    fairness_value,
    gradient_mapping_norm,
    log_variance_grad,
    p_from_score,
    participation_variance,
    per_sample_ce,
    sample_weights_lower,
    softmax_rows,
    solve_lower_level,
    solve_penalized,
    tilted_allocation,
    val_loss_and_grad,
    weighted_ce_and_grad,
)
from .sampling import (
    dependent_rounding,
    project_policy,
    project_resource,
    sample_clients,
    standardize,
    uniform_policy,
    uniform_resource,
)


def draw_client_batches(selected, data, size, rng):
    rows, owners = [], []
    for i in selected:
        idxs = data["client_idx"][i]
        pick = rng.choice(idxs, size=size, replace=len(idxs) < size)
        rows.append(pick)
        owners.append(np.full(size, i, dtype=np.int64))
    return np.concatenate(rows), np.concatenate(owners)


def summed_minibatch_grad(w, rows, batch_size, data):
    x, yoh = data["x_tr"][rows], data["yoh_tr"][rows]
    s = softmax_rows(x @ w)
    return x.T @ (s - yoh) / batch_size


def inner_tracking(p, z, y, lam, data, cfg, rng, track_y=True, shared_batches=True):
    """Track the original and penalized lower solutions using the same client draws."""
    m, b, rho = cfg["participation_budget"], cfg["grad_batch_b"], cfg["rho"]
    gamma_z = cfg["gamma_z"]
    gamma_y = cfg["gamma_y_times_lambda"] / lam
    z = z.copy()
    y = y.copy() if track_y else None

    for _ in range(cfg["inner_rounds_T"]):
        selected = sample_clients(p, rng)
        rows, _ = draw_client_batches(selected, data, b, rng)
        gz = summed_minibatch_grad(z, rows, b, data)
        z = z - gamma_z * (gz / m + rho * z)
        if track_y:
            rows_y = rows if shared_batches else draw_client_batches(selected, data, b, rng)[0]
            gy = summed_minibatch_grad(y, rows_y, b, data)
            _, g_val = val_loss_and_grad(y, data)
            y = y - gamma_y * (g_val + lam * gy / m + lam * rho * y)
    return z, y


def crn_feedback(selected, z_bar, y_bar, data, cfg, rng):
    """Return the per-client loss differences on paired examples."""
    m_fb = cfg["feedback_batch_m"]
    rows, owners = draw_client_batches(selected, data, m_fb, rng)
    x, y = data["x_tr"][rows], data["y_tr"][rows]
    diff = per_sample_ce(y_bar, x, y) - per_sample_ce(z_bar, x, y)
    return np.array([np.mean(diff[owners == i]) for i in selected], dtype=np.float64)


def run_policy_learning(run_spec, run_id, seed, data, profile, cfg):
    """Track both models, then update the policy using the average of A feedback draws."""
    rng = np.random.default_rng(1000 * seed + 17 * run_id + 1)
    n, m = cfg["num_clients"], cfg["participation_budget"]
    lam = cfg["penalty_lambda"]
    trials = int(run_spec["trials"])
    beta = cfg["vr_beta_mult"] * cfg["lambda_C"] / cfg["nu"] if run_spec["vr"] else 0.0
    mom = cfg["v_ema_momentum"]

    p = uniform_policy(cfg)
    r = uniform_resource(cfg)
    z = np.zeros((data["dim"], data["num_classes"]))
    y = np.zeros((data["dim"], data["num_classes"]))
    v_est = np.full(n, np.nan)

    rows, snapshots = [], []
    w_star = None
    last_exact = None
    start = time.time()

    for k in range(cfg["outer_iters_K"] + 1):
        if k % cfg["mc_snapshot_every"] == 0 or k == cfg["outer_iters_K"]:
            snapshots.append({"k": k, "p": p.copy(), "r": r.copy()})

        if k % cfg["exact_eval_every"] == 0 or k == cfg["outer_iters_K"]:
            v_eff = effective_variance_weights(v_est, cfg)
            ex = exact_hypergradient(p, r, data, profile, cfg, beta=beta, v=v_eff, w_warm=w_star)
            w_star = ex["w_star"]
            last_exact = ex
            rows.append(
                {
                    "seed": seed,
                    "method": run_spec["name"],
                    "k": k,
                    "grad_map_norm_own": gradient_mapping_norm(
                        p, r, ex["grad_p_own"], ex["grad_r"], cfg
                    ),
                    "grad_map_norm_phi": gradient_mapping_norm(
                        p, r, ex["grad_p_phi"], ex["grad_r"], cfg
                    ),
                    "phi": ex["phi"],
                    "phi_own": ex["phi_own"],
                    "val_loss_star": ex["val_loss"],
                    "test_acc_star": ex["test_acc"],
                    "C_bar": cost_surrogate(p, ex["cost"], cfg["nu"]),
                    "Omega": fairness_value(p, cfg),
                    "V_p": participation_variance(p, v_eff, m),
                    "z_dist_to_w_star": float(np.linalg.norm(z - w_star)),
                    "p_min": float(np.min(p)),
                    "p_max": float(np.max(p)),
                    "p_std": float(np.std(p)),
                    "r_min": float(np.min(r)),
                    "r_max": float(np.max(r)),
                    "cg_iters": ex["cg_iters"],
                }
            )
            print(
                f"[seed={seed}][{run_spec['name']}] k={k:03d}, "
                f"|G|={rows[-1]['grad_map_norm_own']:.4e}, Phi={ex['phi']:.4f}, "
                f"val={ex['val_loss']:.4f}, acc={ex['test_acc']:.4f}, "
                f"p_std={np.std(p):.4f}, time={time.time() - start:.0f}s"
            )

        if k == cfg["outer_iters_K"]:
            break

        z, y = inner_tracking(p, z, y, lam, data, cfg, rng, track_y=True)

        infl = np.zeros(n)
        for _ in range(trials):
            selected = sample_clients(p, rng)
            scaled = lam * crn_feedback(selected, z, y, data, cfg, rng)
            infl[selected] += scaled / p[selected]
            if k < cfg["v_freeze_after"]:
                for i, val in zip(selected, scaled):
                    v_est[i] = (
                        val**2
                        if not np.isfinite(v_est[i])
                        else mom * v_est[i] + (1.0 - mom) * val**2
                    )
        infl /= m * trials

        c = profile.client_cost(r)
        dcdp, dcdr, _ = cost_surrogate_grads(p, c, profile.client_cost_grad(r), cfg["nu"])
        q_p = cfg["lambda_C"] * dcdp + cfg["lambda_Omega"] * fairness_grad(p, cfg) + infl
        if beta > 0.0:
            q_p = q_p + beta * log_variance_grad(p, effective_variance_weights(v_est, cfg), m)
        q_r = cfg["lambda_C"] * dcdr

        p = project_policy(p - cfg["policy_lr"] * q_p, cfg)
        r = project_resource(r - cfg["resource_lr"] * q_r, cfg)

    final_state = {
        "p": p,
        "r": r,
        "v": effective_variance_weights(v_est, cfg),
        "beta": beta,
        "exact": last_exact,
        "snapshots": snapshots,
    }
    return rows, final_state


def run_direction_error_experiment(seed, data, profile, cfg):
    """Compare the direction estimates against the implicit hypergradient."""
    rng = np.random.default_rng(1000 * seed + 999)
    m = cfg["participation_budget"]
    p0 = uniform_policy(cfg)
    r0 = uniform_resource(cfg)

    ex = exact_hypergradient(p0, r0, data, profile, cfg)
    w_star, g_true = ex["w_star"], ex["grad_p_phi"]
    base = cfg["lambda_C"] * ex["dcdp"] + cfg["lambda_Omega"] * fairness_grad(p0, cfg)
    g_norm = float(np.linalg.norm(g_true))
    f_star = client_losses(w_star, data)

    tau = cfg["lite_tau"]
    if tau is None:
        # Fit the scalar step to the reference influence at the uniform policy.
        wts = sample_weights_lower(p0, data, cfg)
        _, _, s = weighted_ce_and_grad(w_star, data["x_tr"], data["yoh_tr"], wts)
        a = np.sum((s - data["yoh_tr"]) * (data["x_tr"] @ ex["g_val"]), axis=1)
        a_i = np.bincount(data["client_of"], weights=a, minlength=len(data["n_i"])) / data["n_i"]
        tau = float(np.sum(-ex["psi"] * a_i) / np.sum(a_i**2))

    print(
        f"[seed={seed}] Fig. 2(a): |grad_p Phi|={g_norm:.4e}, "
        f"|psi/M|={ex['infl_norm']:.4e}, |cost part|={ex['cost_norm']:.4e}, tau={tau:.3f}"
    )

    def init_tracker(target):
        if cfg["fig_a_tracker_init"] == "targets":
            return target.copy()
        if cfg["fig_a_tracker_init"] == "lower_solution":
            return w_star.copy()
        return np.zeros_like(w_star)

    variants = [("FedBGT", True)]
    if cfg["fig_a_independent_batches"]:
        variants.append(("FedBGT (independent batches)", False))

    rows = []
    for lam in cfg["fig_a_lambda_grid"]:
        lam = float(lam)
        y_star = solve_penalized(p0, lam, data, cfg, w0=w_star)
        d_exact = base + lam * (client_losses(y_star, data) - f_star) / m
        rows.append(
            {
                "seed": seed,
                "method": "Exact proxy d_lambda",
                "lambda": lam,
                "rep": 0,
                "rel_error": float(np.linalg.norm(d_exact - g_true)) / g_norm,
            }
        )

        for name, shared in variants:
            for rep in range(cfg["fig_a_repeats"]):
                z_bar, y_bar = inner_tracking(
                    p0,
                    init_tracker(w_star),
                    init_tracker(y_star),
                    lam,
                    data,
                    cfg,
                    rng,
                    shared_batches=shared,
                )
                d_hat = base + lam * (client_losses(y_bar, data) - client_losses(z_bar, data)) / m
                rows.append(
                    {
                        "seed": seed,
                        "method": name,
                        "lambda": lam,
                        "rep": rep,
                        "rel_error": float(np.linalg.norm(d_hat - g_true)) / g_norm,
                    }
                )
        print(f"[seed={seed}] Fig. 2(a): lambda={lam:g} done")

    lite_lam = float(cfg["lite_lambda"])
    _, g_val_star = val_loss_and_grad(w_star, data)
    y_tilde = w_star - (tau / lite_lam) * g_val_star
    d_lite_exact = base + lite_lam * (client_losses(y_tilde, data) - f_star) / m
    rows.append(
        {
            "seed": seed,
            "method": "FedBGT-Lite (exact z)",
            "lambda": np.nan,
            "rep": 0,
            "rel_error": float(np.linalg.norm(d_lite_exact - g_true)) / g_norm,
            "tau": tau,
        }
    )

    for rep in range(cfg["fig_a_repeats"]):
        z_bar, _ = inner_tracking(
            p0, init_tracker(w_star), None, lite_lam, data, cfg, rng, track_y=False
        )
        _, g_val_z = val_loss_and_grad(z_bar, data)
        y_tilde = z_bar - (tau / lite_lam) * g_val_z
        d_lite = base + lite_lam * (client_losses(y_tilde, data) - client_losses(z_bar, data)) / m
        rows.append(
            {
                "seed": seed,
                "method": "FedBGT-Lite",
                "lambda": np.nan,
                "rep": rep,
                "rel_error": float(np.linalg.norm(d_lite - g_true)) / g_norm,
                "tau": tau,
            }
        )

    return rows, tau


def response_rule_prediction(s, v, beta_tilde, cfg, iters=100):
    m, n = cfg["participation_budget"], cfg["num_clients"]
    lam_om, p_lo, p_hi = cfg["lambda_Omega"], cfg["p_min"], cfg["p_max"]

    def p_given_eta(eta):
        def dphi(pv):
            return 2.0 * lam_om * (pv - m / n) - beta_tilde * v / (m**2 * pv**2) - (s - eta)

        lo = np.full(n, p_lo)
        hi = np.full(n, p_hi)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            pos = dphi(mid) > 0
            hi = np.where(pos, mid, hi)
            lo = np.where(pos, lo, mid)
        out = 0.5 * (lo + hi)
        out = np.where(dphi(np.full(n, p_lo)) >= 0, p_lo, out)
        out = np.where(dphi(np.full(n, p_hi)) <= 0, p_hi, out)
        return out

    span = np.max(np.abs(s)) + 2.0 * lam_om + beta_tilde * np.max(v) / (m**2 * p_lo**2) + 1.0
    eta_lo, eta_hi = -span, span
    for _ in range(iters):
        eta = 0.5 * (eta_lo + eta_hi)
        if np.sum(p_given_eta(eta)) > m:
            eta_lo = eta
        else:
            eta_hi = eta
    eta = 0.5 * (eta_lo + eta_hi)
    return p_given_eta(eta), eta


def build_response_rows(seed, method, state, data, profile, cfg):
    m = cfg["participation_budget"]
    p_bar, r_bar, v = state["p"], state["r"], state["v"]
    ex = exact_hypergradient(p_bar, r_bar, data, profile, cfg)
    s = -ex["psi"] / m - cfg["lambda_C"] * ex["dcdp"]
    beta_tilde = state["beta"] / participation_variance(p_bar, v, m) if state["beta"] > 0 else 0.0
    p_pred, eta = response_rule_prediction(s, v, beta_tilde, cfg)
    psi = ex["psi"]
    p_ref, _ = response_rule_prediction(s + psi / m, v, beta_tilde, cfg)

    rows = []
    for i in range(cfg["num_clients"]):
        rows.append(
            {
                "seed": seed,
                "method": method,
                "client_id": i,
                "s_i": float(s[i]),
                "psi_i": float(psi[i]),
                "cost_marginal_i": float(cfg["lambda_C"] * ex["dcdp"][i]),
                "p_learned": float(p_bar[i]),
                "p_predicted": float(p_pred[i]),
                "p_no_influence": float(p_ref[i]),
                "v_i": float(v[i]),
                "client_cost": float(ex["cost"][i]),
                "eta_bar": float(eta),
                "beta_tilde": float(beta_tilde),
            }
        )

    lam_om = cfg["lambda_Omega"]
    direction = {
        "seed": seed,
        "method": method,
        "dispersion_bound": float(np.linalg.norm(psi - np.mean(psi)) / (2.0 * m * lam_om)),
    }
    for name, p in [("learned", p_bar), ("predicted", p_pred)]:
        shift = p - p_ref
        direction[f"lin_val_change_{name}"] = float(psi @ shift / m)
        direction[f"direction_bound_{name}"] = float(-2.0 * lam_om * np.sum(shift**2))
        direction[f"shift_norm_{name}"] = float(np.linalg.norm(shift))
        direction[f"corr_shift_psi_{name}"] = float(np.corrcoef(shift, psi)[0, 1])
    return rows, direction


def monte_carlo_cost_check(p, r, profile, cfg, rng):
    c = profile.client_cost(r)
    ind = dependent_rounding(p, rng, num_draws=int(cfg["mc_samples"]))
    sizes = ind.sum(axis=1)
    c_s = np.max(np.where(ind > 0, c[None, :], -np.inf), axis=1)
    nu = cfg["nu"]
    er = float((np.max(nu * c_s) + np.log(np.mean(np.exp(nu * c_s - np.max(nu * c_s))))) / nu)
    c_bar = cost_surrogate(p, c, nu)
    log_m_nu = np.log(cfg["participation_budget"]) / nu
    mean_cs = float(np.mean(c_s))
    return {
        "E_cS": mean_cs,
        "ER_nu": er,
        "C_bar": c_bar,
        "logM_over_nu": float(log_m_nu),
        "ineq_E_le_ER": bool(mean_cs <= er + 1e-9),
        "ineq_ER_le_Cbar": bool(er <= c_bar + 1e-6),
        "ineq_Cbar_le_ER_plus": bool(c_bar <= er + log_m_nu + 1e-6),
        "rel_gap_Cbar_vs_E": float((c_bar - mean_cs) / mean_cs),
        "rel_gap_Cbar_vs_ER": float((c_bar - er) / er),
        "max_inclusion_error": float(np.max(np.abs(ind.mean(axis=0) - p))),
        "all_sizes_equal_M": bool(np.all(sizes == cfg["participation_budget"])),
    }


def build_plane_and_mc_rows(seed, states, profile, cfg):
    """Hold the resource vector and second moments fixed at the VR solution."""
    m, nu = cfg["participation_budget"], cfg["nu"]
    vr_state = states["FedBGT-VR (A=1)"]
    r_common, v_common = vr_state["r"], vr_state["v"]
    c = profile.client_cost(r_common)

    policies = {
        "Uniform": uniform_policy(cfg),
        "Cost-only": p_from_score(-standardize(c), cfg, temp=cfg["cost_policy_temp"]),
        "FedBGT": states[cfg["fig_c_fedbgt_run"]]["p"],
        "FedBGT-VR": vr_state["p"],
        "Tilted allocation": tilted_allocation(v_common, c, cfg),
    }
    # This diagnostic uses the unconstrained bound. Figure 2(c) is evaluated in bounds.py.
    log_gamma = 2.0 * np.log(np.sum(np.sqrt(v_common) / m * np.exp(nu * c / 2.0)))

    plane_rows = []
    for name, p in policies.items():
        c_bar = cost_surrogate(p, c, nu)
        log_v = float(np.log(participation_variance(p, v_common, m)))
        plane_rows.append(
            {
                "seed": seed,
                "policy": name,
                "C_bar": c_bar,
                "log_V": log_v,
                "lower_bound_log_V": float(log_gamma - nu * c_bar),
                "gap_to_bound": float(log_v - (log_gamma - nu * c_bar)),
                "log_Gamma": float(log_gamma),
                "nu": nu,
            }
        )

    c_bars = [row["C_bar"] for row in plane_rows]
    grid = np.linspace(min(c_bars) - 1.0, max(c_bars) + 1.0, 50)
    line_rows = [
        {"seed": seed, "C_bar": float(x), "lower_bound_log_V": float(log_gamma - nu * x)}
        for x in grid
    ]

    rng = np.random.default_rng(1000 * seed + 4242)
    mc_rows = []
    for name, p in policies.items():
        out = monte_carlo_cost_check(p, r_common, profile, cfg, rng)
        mc_rows.append({"seed": seed, "policy": name, "k": np.nan, **out})
    for snap in states[cfg["fig_c_fedbgt_run"]]["snapshots"]:
        out = monte_carlo_cost_check(snap["p"], snap["r"], profile, cfg, rng)
        mc_rows.append(
            {"seed": seed, "policy": f"{cfg['fig_c_fedbgt_run']} trajectory", "k": snap["k"], **out}
        )
    return plane_rows, line_rows, mc_rows


def run_memory_tracking_experiment(seed, data, cfg):
    """Start at the optimum and share the sampling sequence across memory weights."""
    n, m, rho = cfg["num_clients"], cfg["participation_budget"], cfg["rho"]
    p0 = uniform_policy(cfg)
    pi = p0 / m
    w_star = solve_lower_level(p0, data, cfg)
    x_cl = [data["x_tr"][idx] for idx in data["client_idx"]]
    y_cl = [data["yoh_tr"][idx] for idx in data["client_idx"]]

    def local_grad(i, w):
        s = softmax_rows(x_cl[i] @ w)
        return x_cl[i].T @ (s - y_cl[i]) / len(x_cl[i])

    g_star = np.stack([local_grad(i, w_star) for i in range(n)])
    lambda_p = float(np.sum((1.0 - p0) * (2.0 - p0) / p0) / m)

    rows = []
    for g_id, gamma in enumerate(cfg["fig_e_gamma_grid"]):
        gamma = float(gamma)
        rounds = int(round(cfg["fig_e_horizon"] / gamma))
        t_avg = rounds - max(1, int(round(cfg["fig_e_avg_fraction"] * rounds)))
        floors = []
        for theta in cfg["fig_e_theta_grid"]:
            theta = float(theta)
            rng = np.random.default_rng([seed, 777, g_id])
            z = w_star.copy()
            memory = g_star.copy()
            err_sum = 0.0
            for t in range(rounds):
                selected = sample_clients(p0, rng)
                fresh = np.zeros_like(z)
                for i in selected:
                    memory[i] = local_grad(i, z)
                    fresh += memory[i]
                h = (1.0 - theta) * fresh / m + theta * np.tensordot(pi, memory, axes=1)
                z = z - gamma * (h + rho * z)
                if t >= t_avg:
                    err_sum += float(np.sum((z - w_star) ** 2))
            floor = err_sum / (rounds - t_avg)
            floors.append(floor)
            rows.append(
                {
                    "seed": seed,
                    "gamma_z": gamma,
                    "theta": theta,
                    "rounds": rounds,
                    "tracking_error": floor,
                    "Lambda_p": lambda_p,
                }
            )
        print(
            f"[seed={seed}] Fig. 2(f): gamma_z={gamma:g}, T={rounds}, floors="
            + ", ".join(f"{v:.3e}" for v in floors)
        )
    return rows


def build_memory_sheets(rows_e):
    df = pd.DataFrame(rows_e)
    summary = (
        df.groupby(["gamma_z", "theta"], as_index=False)
        .agg(
            mean=("tracking_error", "mean"),
            std=("tracking_error", "std"),
            count=("tracking_error", "count"),
        )
        .fillna(0.0)
    )
    fresh = summary[summary["theta"] == 0.0].set_index("gamma_z")["mean"]
    summary["fresh_mean"] = summary["gamma_z"].map(fresh)
    summary["ratio_to_fresh"] = summary["mean"] / summary["fresh_mean"]
    summary["first_term_reference"] = (1.0 - summary["theta"]) ** 2 * summary["fresh_mean"]
    return {"fig2e_memory": df, "fig2e_summary": summary}
