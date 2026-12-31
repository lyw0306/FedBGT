"""Constrained cost–variance bound in Proposition 1."""

import numpy as np
import pandas as pd

from .logistic import cost_surrogate, p_from_score, participation_variance
from .sampling import standardize


def _proxy_weights(v, cfg):
    m = cfg["participation_budget"]
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or np.any(v <= 0):
        raise ValueError("Expected a vector of positive, finite weights.")
    if not 0 < cfg["p_min"] < m / v.size < cfg["p_max"] <= 1:
        raise ValueError("The uniform policy must lie strictly inside the probability bounds.")
    return v / m**2


def _constrained_optimum(cost, v, cfg):
    """Minimize log(A B) with A = d @ p and B = sum(a / p) on the capped simplex."""
    m, lower, upper = cfg["participation_budget"], cfg["p_min"], cfg["p_max"]
    a = _proxy_weights(v, cfg)
    x = cfg["nu"] * np.asarray(cost, dtype=float)
    if x.shape != a.shape or not np.isfinite(x).all():
        raise ValueError("Expected one finite cost per client.")
    d = np.exp(x - x.max())

    # At the optimum p minimizes A + t B with t = A / B.
    left, right = np.min(d * lower**2 / a), np.max(d * upper**2 / a)
    for _ in range(60):
        t = np.sqrt(left * right)
        u = t * a
        lo, hi = np.min(u / upper**2 - d), np.max(u / lower**2 - d)
        for _ in range(65):
            eta = (lo + hi) / 2
            p = np.maximum(lower, np.sqrt(u / np.maximum(d + eta, u / upper**2)))
            if p.sum() > m:
                lo = eta
            else:
                hi = eta
        A, B = d @ p, np.sum(a / p)
        if A > t * B:
            left = t
        else:
            right = t

    # The minimum linearized objective fills the cheapest coordinates first.
    g = d / A - a / (B * p**2)
    room = upper - lower
    q = lower + np.clip(m - len(p) * lower - room * np.arange(len(p)), 0, room)
    if abs(p.sum() - m) > 1e-8 or abs(np.sort(g) @ q - g @ p) > 1e-8:
        raise ArithmeticError("The candidate allocation failed the optimality check.")
    return x.max() + np.log(A) + np.log(B), p


def log_product_bound(cost, v, cfg):
    """Return the log of the constrained lower bound in Proposition 1."""
    return _constrained_optimum(cost, v, cfg)[0]


def min_proxy_policy(v, cfg):
    """Minimize the variance proxy with the same probability bounds and budget."""
    m, lower, upper = cfg["participation_budget"], cfg["p_min"], cfg["p_max"]
    # The multiplier sets a common scale before clipping to the probability bounds.
    w = np.sqrt(_proxy_weights(v, cfg))
    lo, hi = 0.0, upper / w.min()
    for _ in range(65):
        scale = (lo + hi) / 2
        p = np.clip(scale * w, lower, upper)
        if p.sum() > m:
            hi = scale
        else:
            lo = scale
    if abs(p.sum() - m) > 1e-8:
        raise ArithmeticError("The minimum-proxy allocation violates the budget.")
    return p


def min_proxy_at_cost(cost, v, reference, cfg):
    """Minimize V subject to the surrogate cost of a feasible reference policy."""
    m, lower, upper = cfg["participation_budget"], cfg["p_min"], cfg["p_max"]
    a = _proxy_weights(v, cfg)
    x = cfg["nu"] * np.asarray(cost, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if x.shape != a.shape or not np.isfinite(x).all() or cfg["nu"] <= 0:
        raise ValueError("Expected one finite cost per client and a positive risk parameter.")
    if (
        ref.shape != a.shape
        or not np.isfinite(ref).all()
        or abs(ref.sum() - m) > 1e-8
        or ref.min() < lower - 1e-10
        or ref.max() > upper + 1e-10
    ):
        raise ValueError("Infeasible reference policy.")

    # At fixed bandwidth, the cost cap is linear in the inclusion probabilities.
    d = np.exp(x - x.max())
    cap = d @ ref
    p = min_proxy_policy(v, cfg)
    if d @ p <= cap + 1e-13:
        return p

    def allocation(mu):
        # For a given cost multiplier, choose eta so the clipped probabilities sum to m.
        shift = mu * d
        lo, hi = np.min(a / upper**2 - shift), np.max(a / lower**2 - shift)
        for _ in range(65):
            eta = (lo + hi) / 2
            p = np.maximum(lower, np.sqrt(a / np.maximum(eta + shift, a / upper**2)))
            if p.sum() > m:
                lo = eta
            else:
                hi = eta
        return p

    left, right = 0.0, 1.0
    for _ in range(80):
        p = allocation(right)
        if d @ p <= cap + 1e-13:
            break
        right *= 2
    else:
        raise ArithmeticError("Could not bracket the cost multiplier.")
    for _ in range(60):
        mid = (left + right) / 2
        candidate = allocation(mid)
        if d @ candidate > cap:
            left = mid
        else:
            right, p = mid, candidate
    if abs(p.sum() - m) > 1e-8 or abs(d @ p - cap) > 1e-9:
        raise ArithmeticError("The allocation failed the cost or participation constraint.")
    return p


def cost_variance(path, *, include_control=False):
    """Compute Fig. 2(c) and optionally the cost-constrained reference in the text."""
    sheets = pd.read_excel(path, sheet_name=["config", "final_policy"])
    settings = dict(sheets["config"][["key", "value"]].values)
    cfg = {key: float(settings[key]) for key in ("nu", "p_min", "p_max", "cost_policy_temp")}
    for key in ("participation_budget", "num_clients"):
        cfg[key] = int(settings[key])

    rows = []
    for seed, group in sheets["final_policy"].groupby("seed"):
        group = group.sort_values("client_id")
        base = group[group.method == "FedBGT (A=1)"]
        vr = group[group.method == "FedBGT-VR (A=1)"]
        for frame in (base, vr):
            if frame["client_id"].tolist() != list(range(cfg["num_clients"])):
                raise ValueError(f"Incomplete A=1 policies for seed {seed}")
        cost, v = vr["client_cost"].to_numpy(), vr["v_i"].to_numpy()
        bound, contact = _constrained_optimum(cost, v, cfg)
        policies = {
            "FedBGT": base["p_i"].to_numpy(),
            "FedBGT-VR": vr["p_i"].to_numpy(),
            "Min. proxy": min_proxy_policy(v, cfg),
            "Cost-only": p_from_score(-standardize(cost), cfg, cfg["cost_policy_temp"]),
            "Bound attained": contact,
        }
        if include_control:
            policies["Min. proxy under cap"] = min_proxy_at_cost(cost, v, policies["Cost-only"], cfg)
        for name, p in policies.items():
            if (
                not np.isfinite(p).all()
                or abs(p.sum() - cfg["participation_budget"]) > 1e-8
                or p.min() < cfg["p_min"] - 1e-10
                or p.max() > cfg["p_max"] + 1e-10
            ):
                raise ValueError(f"Infeasible {name} policy for seed {seed}")
            c_bar = cost_surrogate(p, cost, cfg["nu"])
            proxy = participation_variance(p, v, cfg["participation_budget"])
            log_v = np.log(proxy)
            rows.append(
                {
                    "seed": seed,
                    "policy": name,
                    "C_bar": c_bar,
                    "V": proxy,
                    "log_V": log_v,
                    "log_Gamma": bound,
                    "gap_to_bound": log_v + cfg["nu"] * c_bar - bound,
                }
            )
    return pd.DataFrame(rows)
