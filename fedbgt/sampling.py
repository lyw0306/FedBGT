"""Projection and dependent rounding for fixed-size client sets."""

import numpy as np


def standardize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return (x - np.mean(x)) / (np.std(x) + eps)


def project_box_simplex(v, target_sum, lower, upper, max_iter=200):
    """Project onto a box with a fixed sum by bisecting the common shift."""
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    if target_sum < n * lower - 1e-10 or target_sum > n * upper + 1e-10:
        raise ValueError(
            f"Infeasible box-simplex: target_sum={target_sum}, "
            f"feasible range=[{n * lower}, {n * upper}]"
        )

    lo = np.min(v - upper) - 1.0
    hi = np.max(v - lower) + 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        x = np.clip(v - mid, lower, upper)
        if np.sum(x) > target_sum:
            lo = mid
        else:
            hi = mid
    x = np.clip(v - hi, lower, upper)

    # Correct the residual on coordinates away from the bounds.
    diff = target_sum - np.sum(x)
    free = np.where((x > lower + 1e-12) & (x < upper - 1e-12))[0]
    if len(free) > 0:
        x[free] += diff / len(free)
        x = np.clip(x, lower, upper)
    return x


def project_policy(p, cfg):
    return project_box_simplex(p, cfg["participation_budget"], cfg["p_min"], cfg["p_max"])


def project_resource(r, cfg):
    return project_box_simplex(r, cfg["resource_total"], cfg["resource_min"], cfg["resource_max"])


def uniform_policy(cfg):
    return np.full(cfg["num_clients"], cfg["participation_budget"] / cfg["num_clients"])


def uniform_resource(cfg):
    return project_resource(
        np.full(cfg["num_clients"], cfg["resource_total"] / cfg["num_clients"]), cfg
    )


def dependent_rounding(p, rng, num_draws=1, tol=1e-9):
    """Draw fixed-size subsets with inclusion probabilities p (Srinivasan, 2001)."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros((num_draws, len(p)), dtype=np.int8)
    carry_idx = -np.ones(num_draws, dtype=np.int64)
    carry_val = np.zeros(num_draws)

    # Each row carries at most one fractional entry to the next column.
    for j in range(len(p)):
        xj = np.full(num_draws, p[j])
        has = carry_idx >= 0
        xc = carry_val
        a = np.minimum(1.0 - xc, xj)
        b = np.minimum(xc, 1.0 - xj)
        up = rng.random(num_draws) < np.where(a + b > 0, b / np.maximum(a + b, 1e-300), 0.0)
        new_xc = np.where(has, np.where(up, xc + a, xc - b), 0.0)
        new_xj = np.where(has, np.where(up, xj - a, xj + b), xj)

        c_int = has & ((new_xc < tol) | (new_xc > 1.0 - tol))
        j_int = (new_xj < tol) | (new_xj > 1.0 - tol)
        rows = np.where(c_int)[0]
        out[rows, carry_idx[rows]] = new_xc[rows] > 0.5
        rows = np.where(j_int)[0]
        out[rows, j] = new_xj[rows] > 0.5

        keep_c = has & ~c_int
        carry_val = np.where(keep_c, new_xc, np.where(~j_int, new_xj, 0.0))
        carry_idx = np.where(keep_c, carry_idx, np.where(~j_int, j, -1))

    rows = np.where(carry_idx >= 0)[0]
    out[rows, carry_idx[rows]] = carry_val[rows] > 0.5
    return out


def sample_clients(p, rng):
    """Return the indices of the selected clients."""
    if not np.all(np.isfinite(p)):
        raise RuntimeError(
            "The participation vector p contains NaN/Inf (the policy update diverged)."
        )
    return np.flatnonzero(dependent_rounding(p, rng)[0])


def participation_entropy(p):
    prob = np.asarray(p) / np.sum(p)
    return float(-np.sum(prob * np.log(prob + 1e-12)))
