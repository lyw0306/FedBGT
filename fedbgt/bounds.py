"""Constrained cost–variance bound in Proposition 1."""

import numpy as np
import pandas as pd

from .logistic import cost_surrogate, p_from_score, participation_variance, tilted_allocation
from .sampling import standardize, uniform_policy


def log_product_bound(cost, v, cfg):
    """Minimize log(A B) with A = d @ p and B = sum(a / p) on the capped simplex."""
    m, lower, upper = cfg["participation_budget"], cfg["p_min"], cfg["p_max"]
    x = cfg["nu"] * np.asarray(cost)
    d = np.exp(x - x.max())
    a = np.asarray(v) / m**2
    if np.any(a <= 0) or not 0 < lower < m / len(d) < upper <= 1:
        raise ValueError("Expected positive weights and a strictly feasible uniform policy.")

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
    return x.max() + np.log(A) + np.log(B)


def cost_variance(path):
    """Compare the A=1 policies using the same VR client costs and second moments."""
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
        bound = log_product_bound(cost, v, cfg)
        policies = {
            "Uniform": uniform_policy(cfg),
            "Cost-only": p_from_score(-standardize(cost), cfg, cfg["cost_policy_temp"]),
            "FedBGT": base["p_i"].to_numpy(),
            "FedBGT-VR": vr["p_i"].to_numpy(),
            "Tilted allocation": tilted_allocation(v, cost, cfg),
        }
        for name, p in policies.items():
            c_bar = cost_surrogate(p, cost, cfg["nu"])
            log_v = np.log(participation_variance(p, v, cfg["participation_budget"]))
            rows.append(
                {
                    "seed": seed,
                    "policy": name,
                    "C_bar": c_bar,
                    "log_V": log_v,
                    "log_Gamma": bound,
                    "gap_to_bound": log_v + cfg["nu"] * c_bar - bound,
                }
            )
    return pd.DataFrame(rows)
