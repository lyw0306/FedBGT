"""Regularized multinomial logistic regression for the MNIST reference problem."""

import gzip
import os
import urllib.request
import warnings

import numpy as np
from scipy.optimize import minimize

from .sampling import project_policy, project_resource, standardize


def softmax_np(x, temp=1.0):
    x = np.asarray(x, dtype=np.float64)
    z = temp * (x - np.max(x))
    e = np.exp(z)
    return e / (np.sum(e) + 1e-12)


MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte",
    "train_labels": "train-labels-idx1-ubyte",
    "test_images": "t10k-images-idx3-ubyte",
    "test_labels": "t10k-labels-idx1-ubyte",
}
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"


def read_idx(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def mnist_file(cfg, name):
    raw_dir = os.path.join(cfg["data_dir"], "MNIST", "raw")
    for path in [os.path.join(raw_dir, name), os.path.join(raw_dir, name + ".gz")]:
        if os.path.exists(path):
            return path
    if not cfg["download_data"]:
        raise FileNotFoundError(f"{name} is not found in {raw_dir}")
    os.makedirs(raw_dir, exist_ok=True)
    target = os.path.join(raw_dir, name + ".gz")
    partial = target + ".part"
    try:
        urllib.request.urlretrieve(MNIST_URL + name + ".gz", partial)
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return target


def load_mnist_arrays(cfg):
    x_train = (
        read_idx(mnist_file(cfg, MNIST_FILES["train_images"])).reshape(-1, 784).astype(np.float64)
        / 255.0
    )
    y_train = read_idx(mnist_file(cfg, MNIST_FILES["train_labels"])).astype(np.int64)
    x_test = (
        read_idx(mnist_file(cfg, MNIST_FILES["test_images"])).reshape(-1, 784).astype(np.float64)
        / 255.0
    )
    y_test = read_idx(mnist_file(cfg, MNIST_FILES["test_labels"])).astype(np.int64)
    return x_train, y_train, x_test, y_test


def add_bias_feature(x):
    return np.hstack([x, np.ones((x.shape[0], 1), dtype=np.float64)])


def one_hot(y, num_classes=10):
    out = np.zeros((len(y), num_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def dirichlet_partition(labels, num_clients, alpha=0.3, num_classes=10, min_size=10, max_tries=100):
    for _ in range(max_tries):
        client_indices = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(labels == c)[0]
            np.random.shuffle(idx_c)
            props = np.random.dirichlet(alpha * np.ones(num_clients))
            split_points = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            split_idx = np.split(idx_c, split_points)
            for i in range(num_clients):
                client_indices[i].extend(split_idx[i].tolist())

        sizes = [len(x) for x in client_indices]
        if min(sizes) >= min_size:
            for i in range(num_clients):
                np.random.shuffle(client_indices[i])
            return [np.asarray(x, dtype=np.int64) for x in client_indices]

    raise RuntimeError(
        "Dirichlet partition failed. Try increasing train_cap or reducing min_client_size."
    )


def client_label_entropy(labels, client_indices, num_classes=10):
    entropies = []
    for idxs in client_indices:
        counts = np.bincount(labels[idxs], minlength=num_classes).astype(np.float64)
        prob = counts / (counts.sum() + 1e-12)
        entropies.append(float(-np.sum(prob * np.log(prob + 1e-12))))
    return np.array(entropies, dtype=np.float64)


def prepare_data(cfg, raw_arrays):
    """Partition the training pool and append a bias feature to each image."""
    x_all, y_all, x_test_all, y_test_all = raw_arrays

    train_indices = np.arange(len(y_all))
    if cfg["train_cap"] is not None:
        np.random.shuffle(train_indices)
        train_indices = train_indices[: min(int(cfg["train_cap"]), len(train_indices))]

    np.random.shuffle(train_indices)
    val_size = int(len(train_indices) * cfg["val_ratio"])
    val_indices = train_indices[:val_size]
    fed_indices = train_indices[val_size:]

    test_indices = np.arange(len(y_test_all))
    if cfg["test_cap"] is not None:
        np.random.shuffle(test_indices)
        test_indices = test_indices[: int(cfg["test_cap"])]

    x_tr = add_bias_feature(x_all[fed_indices])
    y_tr = y_all[fed_indices]

    client_idx = dirichlet_partition(
        y_tr,
        cfg["num_clients"],
        alpha=cfg["alpha_dir"],
        num_classes=10,
        min_size=cfg["min_client_size"],
    )
    client_of = np.zeros(len(y_tr), dtype=np.int64)
    for i, idxs in enumerate(client_idx):
        client_of[idxs] = i

    data = {
        "x_tr": x_tr,
        "x_tr_sq": x_tr**2,
        "y_tr": y_tr,
        "yoh_tr": one_hot(y_tr),
        "client_idx": client_idx,
        "client_of": client_of,
        "n_i": np.array([len(x) for x in client_idx], dtype=np.float64),
        "x_val": add_bias_feature(x_all[val_indices]),
        "y_val": y_all[val_indices],
        "yoh_val": one_hot(y_all[val_indices]),
        "x_te": add_bias_feature(x_test_all[test_indices]),
        "y_te": y_test_all[test_indices],
        "dim": x_tr.shape[1],
        "num_classes": 10,
    }
    data["label_entropy"] = client_label_entropy(y_tr, client_idx)
    return data


def logsumexp_rows(z):
    zmax = np.max(z, axis=1, keepdims=True)
    return (zmax + np.log(np.sum(np.exp(z - zmax), axis=1, keepdims=True)))[:, 0]


def softmax_rows(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def per_sample_ce(w, x, y):
    z = x @ w
    return logsumexp_rows(z) - z[np.arange(len(y)), y]


def weighted_ce_and_grad(w, x, yoh, wts):
    z = x @ w
    lse = logsumexp_rows(z)
    s = np.exp(z - lse[:, None])
    loss = float(np.sum(wts * (lse - np.sum(z * yoh, axis=1))))
    grad = x.T @ (wts[:, None] * (s - yoh))
    return loss, grad, s


def hessian_vector_product(v, x, wts, rho, s):
    a = x @ v
    b = s * (a - np.sum(s * a, axis=1, keepdims=True))
    return x.T @ (wts[:, None] * b) + rho * v


def hessian_diagonal(x_sq, s, wts, rho):
    return x_sq.T @ (wts[:, None] * s * (1.0 - s)) + rho


def sample_weights_lower(p, data, cfg):
    pi = np.asarray(p, dtype=np.float64) / cfg["participation_budget"]
    return pi[data["client_of"]] / data["n_i"][data["client_of"]]


def client_losses(w, data):
    losses = per_sample_ce(w, data["x_tr"], data["y_tr"])
    sums = np.bincount(data["client_of"], weights=losses, minlength=len(data["n_i"]))
    return sums / data["n_i"]


def val_loss_and_grad(w, data):
    n_val = len(data["y_val"])
    wts = np.full(n_val, 1.0 / n_val)
    loss, grad, _ = weighted_ce_and_grad(w, data["x_val"], data["yoh_val"], wts)
    return loss, grad


def test_accuracy(w, data):
    pred = np.argmax(data["x_te"] @ w, axis=1)
    return float(np.mean(pred == data["y_te"]))


def solve_lbfgs(fun, d, c, cfg, w0):
    x0 = np.zeros(d * c) if w0 is None else w0.ravel()
    res = minimize(
        fun,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={
            "gtol": cfg["lbfgs_gtol"],
            "ftol": 1e-15,
            "maxiter": cfg["lbfgs_maxiter"],
            "maxcor": 30,
        },
    )
    if not res.success:
        warnings.warn(
            f"L-BFGS-B stopped after {res.nit} iterations ({res.message})", RuntimeWarning
        )
    return res.x.reshape(d, c)


def solve_lower_level(p, data, cfg, w0=None):
    d, c = data["dim"], data["num_classes"]
    wts = sample_weights_lower(p, data, cfg)
    rho = cfg["rho"]

    def fun(wflat):
        w = wflat.reshape(d, c)
        loss, grad, _ = weighted_ce_and_grad(w, data["x_tr"], data["yoh_tr"], wts)
        return loss + 0.5 * rho * float(np.sum(w * w)), (grad + rho * w).ravel()

    return solve_lbfgs(fun, d, c, cfg, w0)


def solve_penalized(p, lam, data, cfg, w0=None):
    d, c = data["dim"], data["num_classes"]
    wts = sample_weights_lower(p, data, cfg)
    rho = cfg["rho"]

    def fun(wflat):
        w = wflat.reshape(d, c)
        loss_g, grad_g, _ = weighted_ce_and_grad(w, data["x_tr"], data["yoh_tr"], wts)
        loss_v, grad_v = val_loss_and_grad(w, data)
        loss = loss_v + lam * (loss_g + 0.5 * rho * float(np.sum(w * w)))
        grad = grad_v + lam * (grad_g + rho * w)
        return loss, grad.ravel()

    return solve_lbfgs(fun, d, c, cfg, w0)


def pcg_solve(hvp_fn, rhs, precond_diag, rtol, maxiter):
    """Solve the Hessian system by diagonally preconditioned conjugate gradients."""
    u = np.zeros_like(rhs)
    if not np.any(rhs):
        return u, 0
    res = rhs.copy()
    zvec = res / precond_diag
    direction = zvec.copy()
    rz = float(np.sum(res * zvec))
    rhs_norm = float(np.linalg.norm(rhs)) + 1e-300
    it = 0
    for it in range(1, maxiter + 1):
        h_dir = hvp_fn(direction)
        step = rz / float(np.sum(direction * h_dir))
        u += step * direction
        res -= step * h_dir
        if np.linalg.norm(res) <= rtol * rhs_norm:
            break
        zvec = res / precond_diag
        rz_new = float(np.sum(res * zvec))
        direction = zvec + (rz_new / rz) * direction
        rz = rz_new
    else:
        warnings.warn("Conjugate gradients reached the iteration limit.", RuntimeWarning)
    return u, it


class ClientCostProfile:
    def __init__(self, cfg, data_sizes, label_entropy):
        n = len(data_sizes)
        rng = np.random.default_rng(cfg["profile_seed"])
        entropy_score = standardize(label_entropy)

        cpu_freq = (
            cfg["cpu_freq_ghz_median"]
            * rng.lognormal(mean=0.0, sigma=cfg["cpu_freq_lognormal_sigma"], size=n)
            * np.exp(-cfg["cost_entropy_corr_compute"] * entropy_score)
        )
        snr_db = cfg["snr_ref_db_median"] + cfg["channel_shadowing_db"] * rng.standard_normal(n)
        snr_ref = (10.0 ** (snr_db / 10.0)) * np.exp(
            -cfg["cost_entropy_corr_channel"] * entropy_score
        )

        self.data_size = np.asarray(data_sizes, dtype=np.float64)
        self.cpu_freq_ghz = cpu_freq
        self.snr_ref = snr_ref
        self.payload_mbits = float(cfg["payload_mbits"])
        self.compute_time = cfg["samples_per_round"] * cfg["cycles_per_sample"] / (cpu_freq * 1e9)

    def comm_time(self, r):
        r = np.asarray(r, dtype=np.float64)
        rate = r * np.log2(1.0 + self.snr_ref / r)
        return self.payload_mbits / rate

    def comm_time_grad(self, r):
        r = np.asarray(r, dtype=np.float64)
        ratio = self.snr_ref / r
        rate = r * np.log2(1.0 + ratio)
        rate_grad = np.log2(1.0 + ratio) - ratio / ((1.0 + ratio) * np.log(2.0))
        return -self.payload_mbits * rate_grad / (rate**2)

    def client_cost(self, r):
        return self.compute_time + self.comm_time(r)

    def client_cost_grad(self, r):
        return self.comm_time_grad(r)


def cost_surrogate(p, c, nu):
    zvec = nu * np.asarray(c, dtype=np.float64)
    zmax = np.max(zvec)
    return float((zmax + np.log(np.sum(p * np.exp(zvec - zmax)))) / nu)


def cost_surrogate_grads(p, c, dc, nu):
    zvec = nu * np.asarray(c, dtype=np.float64)
    e = np.exp(zvec - np.max(zvec))
    denom = float(np.sum(p * e))
    dcdp = e / (nu * denom)
    omega = p * e / denom
    dcdr = omega * dc
    return dcdp, dcdr, omega


def fairness_value(p, cfg):
    m, n = cfg["participation_budget"], cfg["num_clients"]
    return float(np.sum((p - m / n) ** 2))


def fairness_grad(p, cfg):
    m, n = cfg["participation_budget"], cfg["num_clients"]
    return 2.0 * (p - m / n)


def participation_variance(p, v, m):
    return float(np.sum(v / (m**2 * p)))


def log_variance_grad(p, v, m):
    return -v / (m**2 * p**2 * participation_variance(p, v, m))


def effective_variance_weights(v_est, cfg):
    v = np.asarray(v_est, dtype=np.float64).copy()
    observed = np.isfinite(v)
    med = float(np.median(v[observed])) if np.any(observed) else 1.0
    med = med if med > 0 else 1.0
    v[~observed] = med
    return np.maximum(v, cfg["v_floor_ratio"] * med)


def gradient_mapping_norm(p, r, grad_p, grad_r, cfg):
    gp = (p - project_policy(p - cfg["policy_lr"] * grad_p, cfg)) / cfg["policy_lr"]
    gr = (r - project_resource(r - cfg["resource_lr"] * grad_r, cfg)) / cfg["resource_lr"]
    return float(np.sqrt(np.sum(gp**2) + np.sum(gr**2)))


def p_from_score(score, cfg, temp=1.0):
    m = cfg["participation_budget"]
    return project_policy(m * softmax_np(score, temp=temp), cfg)


def tilted_allocation(v, c, cfg):
    m = cfg["participation_budget"]
    zvec = 0.5 * np.log(v) - 0.5 * cfg["nu"] * c
    weights = np.exp(zvec - np.max(zvec))
    return project_policy(m * weights / np.sum(weights), cfg)


def exact_hypergradient(p, r, data, profile, cfg, beta=0.0, v=None, w_warm=None):
    """Evaluate the reference direction by implicit differentiation at the lower solution."""
    m = cfg["participation_budget"]
    w_star = solve_lower_level(p, data, cfg, w0=w_warm)

    wts = sample_weights_lower(p, data, cfg)
    _, _, s = weighted_ce_and_grad(w_star, data["x_tr"], data["yoh_tr"], wts)
    val_loss, g_val = val_loss_and_grad(w_star, data)

    precond = hessian_diagonal(data["x_tr_sq"], s, wts, cfg["rho"])
    u, cg_iters = pcg_solve(
        lambda vec: hessian_vector_product(vec, data["x_tr"], wts, cfg["rho"], s),
        g_val,
        precond,
        cfg["cg_rtol"],
        cfg["cg_maxiter"],
    )

    a = np.sum((s - data["yoh_tr"]) * (data["x_tr"] @ u), axis=1)
    psi = -np.bincount(data["client_of"], weights=a, minlength=len(data["n_i"])) / data["n_i"]

    c = profile.client_cost(r)
    dc = profile.client_cost_grad(r)
    dcdp, dcdr, _ = cost_surrogate_grads(p, c, dc, cfg["nu"])
    infl_part = psi / m
    cost_part = cfg["lambda_C"] * dcdp
    fair_part = cfg["lambda_Omega"] * fairness_grad(p, cfg)

    grad_p_phi = cost_part + fair_part + infl_part
    grad_r = cfg["lambda_C"] * dcdr
    phi = (
        val_loss
        + cfg["lambda_C"] * cost_surrogate(p, c, cfg["nu"])
        + cfg["lambda_Omega"] * fairness_value(p, cfg)
    )

    grad_p_own, phi_own = grad_p_phi.copy(), phi
    if beta > 0.0:
        grad_p_own = grad_p_phi + beta * log_variance_grad(p, v, m)
        phi_own = phi + beta * np.log(participation_variance(p, v, m))

    return {
        "w_star": w_star,
        "u": u,
        "g_val": g_val,
        "psi": psi,
        "cost": c,
        "dcdp": dcdp,
        "grad_p_phi": grad_p_phi,
        "grad_p_own": grad_p_own,
        "grad_r": grad_r,
        "phi": phi,
        "phi_own": phi_own,
        "val_loss": val_loss,
        "test_acc": test_accuracy(w_star, data),
        "infl_norm": float(np.linalg.norm(infl_part)),
        "cost_norm": float(np.linalg.norm(cost_part)),
        "fair_norm": float(np.linalg.norm(fair_part)),
        "cg_iters": cg_iters,
    }
