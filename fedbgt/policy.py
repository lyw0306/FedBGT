"""Latency model, FedBGT-Lite policy updates and comparison rules."""

import numpy as np

from .sampling import project_policy, project_resource, standardize, uniform_policy


def softmax_np(x, temp=1.0):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(temp * (x - np.max(x)))
    return e / np.sum(e)


class ClientCostProfile:
    """Per-client computation and uplink times in seconds. Bandwidth is in MHz."""

    def __init__(self, cfg, partitions, entropy, num_params):
        n = cfg["num_clients"]
        rng = np.random.default_rng(cfg["profile_seed"])
        score = standardize(entropy)
        self.cpu_freq_ghz = (
            cfg["cpu_freq_ghz_median"]
            * rng.lognormal(0.0, cfg["cpu_freq_lognormal_sigma"], n)
            * np.exp(-cfg["cost_entropy_corr_compute"] * score)
        )
        snr_db = cfg["snr_ref_db_median"] + cfg["channel_shadowing_db"] * rng.standard_normal(n)
        self.snr_ref = 10.0 ** (snr_db / 10.0) * np.exp(-cfg["cost_entropy_corr_channel"] * score)
        self.compute_time = (
            cfg["local_steps"]
            * cfg["batch_size"]
            * cfg["cycles_per_sample"]
            / (self.cpu_freq_ghz * 1e9)
        )
        if cfg["cost_model"] == "comp_dominated":
            self.compute_time = self.compute_time * cfg["comp_dominated_scale"]
        self.payload_mbits = cfg["bits_per_param"] * num_params / 1e6
        self.data_size = np.array([len(x) for x in partitions], dtype=np.float64)

    def comm_time(self, r):
        return self.payload_mbits / (r * np.log2(1.0 + self.snr_ref / r))

    def comm_time_grad(self, r):
        ratio = self.snr_ref / r
        rate = r * np.log2(1.0 + ratio)
        rate_grad = np.log2(1.0 + ratio) - ratio / ((1.0 + ratio) * np.log(2.0))
        return -self.payload_mbits * rate_grad / rate**2

    def client_cost(self, r):
        return self.compute_time + self.comm_time(r)

    def round_cost(self, selected, r, overhead):
        compute_factor, comm_factor, server_time = overhead
        costs = (
            compute_factor * self.compute_time[selected] + comm_factor * self.comm_time(r)[selected]
        )
        return float(np.max(costs)) + server_time


def round_overhead(spec, cfg):
    """Compute and communication multipliers, followed by server time per round."""
    if spec["rule"] == "lite":
        extra_compute = (
            2.0 * cfg["lite_feedback_m"] / (3.0 * cfg["local_steps"] * cfg["batch_size"])
        )
        return 1.0 + extra_compute, 1.0 + cfg["lite_downlink_ratio"], cfg["server_time_lite"]
    if spec["rule"] == "valoort":
        return 1.0, 1.0, cfg["server_time_valoort"]
    return 1.0, 1.0, 0.0


def cost_surrogate(p, c, nu):
    z = nu * np.asarray(c)
    return float((np.max(z) + np.log(np.sum(p * np.exp(z - np.max(z))))) / nu)


def cost_surrogate_grads(p, c, dc, nu):
    """Derivatives of the log-sum-exp latency with respect to participation and bandwidth."""
    e = np.exp(nu * np.asarray(c) - np.max(nu * np.asarray(c)))
    denom = np.sum(p * e)
    return e / (nu * denom), p * e * dc / denom


def participation_variance(p, v, m):
    return float(np.sum(v / (m**2 * p)))


def effective_v(v_est, cfg):
    """Use the median observed second moment until a client sends feedback."""
    v = np.asarray(v_est, dtype=np.float64).copy()
    seen = np.isfinite(v)
    med = float(np.median(v[seen])) if np.any(seen) and np.median(v[seen]) > 0 else 1.0
    v[~seen] = med
    return np.maximum(v, cfg["v_floor_ratio"] * med)


def resource_step(p, r, profile, cfg):
    _, dcdr = cost_surrogate_grads(p, profile.client_cost(r), profile.comm_time_grad(r), cfg["nu"])
    # resource_lr includes the weight on the system cost.
    return project_resource(r - cfg["resource_lr"] * dcdr, cfg), float(np.linalg.norm(dcdr))


def lite_policy_step(p, r, selected, signal, v, beta, profile, cfg):
    """Update inclusion probabilities using centered feedback from the selected clients."""
    m, n = cfg["participation_budget"], cfg["num_clients"]
    dcdp, _ = cost_surrogate_grads(p, profile.client_cost(r), profile.comm_time_grad(r), cfg["nu"])
    parts = {
        "cost": cfg["lambda_C"] * dcdp,
        "fair": cfg["lambda_Omega"] * 2.0 * (p - m / n),
        "infl": np.zeros_like(p),
        "vr": np.zeros_like(p),
    }
    parts["infl"][selected] = signal / (m * p[selected])
    if beta > 0:
        parts["vr"] = -beta * v / (m**2 * p**2 * participation_variance(p, v, m))
    q_p = sum(parts.values())
    norms = {f"q_{k}_norm": float(np.linalg.norm(val)) for k, val in parts.items()}
    return project_policy(p - cfg["policy_lr"] * q_p, cfg), norms


def known_part_init(r, profile, cfg, beta=0.0, iters=2000):
    """Initialize participation by minimizing cost, fairness and the optional variance penalty."""
    m, n = cfg["participation_budget"], cfg["num_clients"]
    c, dc = profile.client_cost(r), profile.comm_time_grad(r)
    v = np.ones(n)

    def objective(p):
        val = cfg["lambda_C"] * cost_surrogate(p, c, cfg["nu"]) + cfg["lambda_Omega"] * np.sum(
            (p - m / n) ** 2
        )
        return val + (beta * np.log(participation_variance(p, v, m)) if beta > 0 else 0.0)

    def gradient(p):
        dcdp, _ = cost_surrogate_grads(p, c, dc, cfg["nu"])
        g = cfg["lambda_C"] * dcdp + cfg["lambda_Omega"] * 2.0 * (p - m / n)
        return g - beta * v / (m**2 * p**2 * participation_variance(p, v, m)) if beta > 0 else g

    p, step = uniform_policy(cfg), 0.01
    for _ in range(iters):
        g, f = gradient(p), objective(p)
        while True:
            q = project_policy(p - step * g, cfg)
            if objective(q) <= f - 1e-4 * np.dot(g, p - q) or step < 1e-10:
                break
            step *= 0.5
        if np.max(np.abs(q - p)) < 1e-10:
            break
        p, step = q, min(2.0 * step, 1.0)
    return p


def p_from_score(score, cfg, temp=1.0):
    return project_policy(cfg["participation_budget"] * softmax_np(score, temp), cfg)


def fill_unseen(values, how="mean"):
    values = np.asarray(values, dtype=np.float64).copy()
    seen = np.isfinite(values)
    if not np.any(seen):
        return np.zeros_like(values)
    values[~seen] = np.max(values[seen]) if how == "max" else np.mean(values[seen])
    return values


def kmeans(points, k, rng, iters=30):
    centers = points[rng.choice(len(points), size=min(k, len(points)), replace=False)]
    for _ in range(iters):
        labels = np.argmin(((points[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        for c in range(len(centers)):
            if np.any(labels == c):
                centers[c] = points[labels == c].mean(axis=0)
    return labels


def baseline_policy(rule, stats, cost, rnd, rng, cfg):
    """Compute the next participation vector for a comparison method."""
    m = cfg["participation_budget"]
    if rule == "uniform":
        return uniform_policy(cfg)
    if rule == "cost":
        return p_from_score(-standardize(cost), cfg, cfg["cost_policy_temp"])
    if rule == "poc":
        return p_from_score(standardize(stats["loss_ema"]), cfg, cfg["loss_policy_temp"])
    if rule == "oort":
        score = cfg["oort_loss_weight"] * standardize(stats["loss_ema"]) - cfg[
            "oort_cost_weight"
        ] * standardize(cost)
        return p_from_score(score, cfg)
    if rule == "valoort":
        score = cfg["valoort_val_weight"] * standardize(
            fill_unseen(stats["val_util"], "max")
        ) - cfg["valoort_cost_weight"] * standardize(cost)
        return p_from_score(score, cfg)
    if rule == "delta":
        # Estimate diversity from the last update and variance from local SGD.
        zeta2 = np.full(cfg["num_clients"], np.nan)
        seen = np.where(stats["seen"])[0]
        if len(seen) > 0:
            g = stats["last_grad"][seen]
            zeta2[seen] = ((g - g.mean(dim=0, keepdim=True)) ** 2).sum(dim=1).double().cpu().numpy()
        score = np.sqrt(
            cfg["delta_alpha_div"] * fill_unseen(zeta2)
            + cfg["delta_alpha_var"] * fill_unseen(stats["grad_var"])
        )
        return (
            uniform_policy(cfg)
            if np.sum(score) <= 0
            else project_policy(m * score / np.sum(score), cfg)
        )
    if rule == "hics":
        # HiCS-FL clusters the class proportions inferred from changes in the output bias.
        est = np.full((cfg["num_clients"], 10), 0.1)
        seen = np.where(stats["seen"])[0]
        if len(seen) > 0:
            db = stats["bias_delta"][seen]
            scale = np.median(np.abs(db)) + 1e-12
            est[seen] = np.vstack(
                [softmax_np(-row / (cfg["hics_bias_temp"] * scale)) for row in db]
            )
        entropy = -np.sum(est * np.log(est + 1e-12), axis=1)
        labels = kmeans(est, cfg["hics_num_clusters"], rng)
        clusters = np.unique(labels)
        p_cluster = softmax_np(
            [entropy[labels == c].mean() for c in clusters],
            cfg["hics_gamma0"] * cfg["hics_gamma_decay"] ** rnd,
        )
        p = np.zeros(cfg["num_clients"])
        for c, pc in zip(clusters, p_cluster):
            members = labels == c
            p[members] = m * pc / members.sum()
        return project_policy(p, cfg)
    raise ValueError(f"Unknown rule: {rule}")


def full_spec(spec, cfg):
    out = {
        "rule": None,
        "beta_mult": 0.0,
        "feedback": "influence",
        "update_resource": True,
        "use_memory": spec.get("rule") == "lite" and cfg["lite_memory"],
    }
    out.update(spec)
    out["beta"] = out["beta_mult"] * cfg["lambda_C"] / cfg["nu"]
    return out
