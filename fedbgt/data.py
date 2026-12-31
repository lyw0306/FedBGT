"""Data splits, client partitions and validation sets."""

import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import datasets

from .models import build_model
from .policy import ClientCostProfile
from .sampling import uniform_resource

NORMALIZATION = {
    "MNIST": ((0.1307,), (0.3081,)),
    "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


def load_dataset(cfg):
    args = {"root": cfg["data_dir"], "download": cfg["download_data"]}
    if cfg["dataset"] == "MNIST":
        train = datasets.MNIST(train=True, **args)
        test = datasets.MNIST(train=False, **args)
        return (
            train.data.unsqueeze(1).contiguous(),
            train.targets.long(),
            test.data.unsqueeze(1).contiguous(),
            test.targets.long(),
        )
    if cfg["dataset"] == "CIFAR10":
        train = datasets.CIFAR10(train=True, **args)
        test = datasets.CIFAR10(train=False, **args)

        def images(ds):
            return torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()

        return (
            images(train),
            torch.as_tensor(train.targets, dtype=torch.long),
            images(test),
            torch.as_tensor(test.targets, dtype=torch.long),
        )
    raise ValueError(f"Unknown dataset: {cfg['dataset']}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(cfg):
    return torch.device(cfg["device"])


def init_device(cfg):
    """Keep loss differences in single precision. TF32 can mask small changes."""
    if get_device(cfg).type == "cuda":
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.benchmark = True
        print(
            f"Device: {torch.cuda.get_device_name(get_device(cfg))} "
            f"(PyTorch {torch.__version__}, CUDA {torch.version.cuda})"
        )
    else:
        print(f"Device: CPU (PyTorch {torch.__version__}).")


def make_set(x, y, device, dataset, augment=False):
    """Keep images as bytes until the mini-batch is requested."""
    mean, std = NORMALIZATION[dataset]
    return {
        "x": x.to(device),
        "y": y.to(device),
        "mean": torch.tensor(mean, device=device).view(1, -1, 1, 1),
        "std": torch.tensor(std, device=device).view(1, -1, 1, 1),
        "augment": augment,
    }


def random_crop_flip(x, pad):
    b, c, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad))
    top = torch.randint(0, 2 * pad + 1, (b, 1, 1, 1), device=x.device)
    left = torch.randint(0, 2 * pad + 1, (b, 1, 1, 1), device=x.device)
    rows = top + torch.arange(h, device=x.device).view(1, 1, h, 1)
    x = x.gather(2, rows.expand(b, c, h, w + 2 * pad))
    cols = left + torch.arange(w, device=x.device).view(1, 1, 1, w)
    x = x.gather(3, cols.expand(b, c, h, w))
    flip = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip, x.flip(3), x)


def get_batch(data, idx, training=False):
    x = data["x"][idx].float() / 255.0
    if training and data["augment"]:
        x = random_crop_flip(x, 4)
    return (x - data["mean"]) / data["std"], data["y"][idx]


def select_validation_indices(pool_indices, pool_labels, n_val, skew_alpha, rng, num_classes=10):
    """Subsample the held-out pool without changing the client partition."""
    n_val = min(int(n_val), len(pool_indices))
    if skew_alpha is None:
        return rng.choice(pool_indices, size=n_val, replace=False)

    props = rng.dirichlet(skew_alpha * np.ones(num_classes))
    counts = np.floor(props * n_val).astype(int)
    available = np.array([np.sum(pool_labels == c) for c in range(num_classes)])
    if np.any(counts > available):
        print("Warning: the held-out pool cannot realize the requested label skew.")
    counts = np.minimum(counts, available)
    while counts.sum() < n_val:
        spare = np.where(counts < available)[0]
        counts[rng.choice(spare, p=props[spare] / props[spare].sum())] += 1
    return np.concatenate(
        [
            rng.choice(pool_indices[pool_labels == c], size=counts[c], replace=False)
            for c in range(num_classes)
            if counts[c] > 0
        ]
    )


def dirichlet_partition(labels, num_clients, alpha, min_size, num_classes=10, max_tries=100):
    for _ in range(max_tries):
        client_indices = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(labels == c)[0]
            np.random.shuffle(idx_c)
            props = np.random.dirichlet(alpha * np.ones(num_clients))
            split_points = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for i, part in enumerate(np.split(idx_c, split_points)):
                client_indices[i].extend(part.tolist())
        if min(len(x) for x in client_indices) >= min_size:
            for idxs in client_indices:
                np.random.shuffle(idxs)
            return client_indices
    raise RuntimeError("Dirichlet partition failed. Increase train_cap or reduce min_client_size.")


def label_entropy(labels, client_indices, num_classes=10):
    out = []
    for idxs in client_indices:
        prob = np.bincount(labels[np.asarray(idxs)], minlength=num_classes) / len(idxs)
        out.append(float(-np.sum(prob * np.log(prob + 1e-12))))
    return np.array(out)


def prepare_seed(cfg, seed, raw):
    """Build one split and latency profile shared by all methods for this seed."""
    set_seed(seed)
    device = get_device(cfg)
    x_train, y_train, x_test, y_test = raw
    all_targets = y_train.numpy()

    train_indices = np.arange(len(y_train))
    if cfg["train_cap"] is not None:
        np.random.shuffle(train_indices)
        train_indices = train_indices[: min(int(cfg["train_cap"]), len(train_indices))]
    np.random.shuffle(train_indices)
    pool_size = int(len(train_indices) * cfg["val_pool_ratio"])
    pool_indices, fed_indices = train_indices[:pool_size], train_indices[pool_size:]

    test_indices = np.arange(len(y_test))
    if cfg["test_cap"] is not None:
        test_indices = np.random.permutation(len(y_test))[: int(cfg["test_cap"])]
    train_eval_indices = np.random.choice(
        len(fed_indices), size=min(cfg["train_eval_size"], len(fed_indices)), replace=False
    )

    # Use a separate stream so validation subsets share the same training split.
    val_rng = np.random.default_rng(10007 * (seed + 1))
    n_val = int(len(train_indices) * cfg["val_ratio"])
    val_indices = select_validation_indices(
        pool_indices, all_targets[pool_indices], n_val, cfg["val_label_skew_alpha"], val_rng
    )

    fed_labels = all_targets[fed_indices]
    partitions = dirichlet_partition(
        fed_labels, cfg["num_clients"], cfg["alpha_dir"], cfg["min_client_size"]
    )
    entropy = label_entropy(fed_labels, partitions)
    num_params = sum(p.numel() for p in build_model(cfg["dataset"]).parameters())
    profile = ClientCostProfile(cfg, partitions, entropy, num_params)

    if cfg["aggregation"] == "data_size":
        omega = profile.data_size / np.mean(profile.data_size)
    elif cfg["aggregation"] == "equal":
        omega = np.ones(cfg["num_clients"])
    else:
        raise ValueError(f"Unknown aggregation: {cfg['aggregation']}")

    # Determine client costs from the original labels, then corrupt the training labels.
    noisy = np.zeros(cfg["num_clients"], dtype=bool)
    y_fed = y_train.clone()
    if cfg["noisy_client_frac"] > 0:
        noise_rng = np.random.default_rng(20011 * (seed + 1))
        num_noisy = int(round(cfg["noisy_client_frac"] * cfg["num_clients"]))
        noisy[noise_rng.choice(cfg["num_clients"], num_noisy, replace=False)] = True
        for cid in np.flatnonzero(noisy):
            idx = fed_indices[np.asarray(partitions[cid])]
            flip = torch.as_tensor(idx[noise_rng.random(len(idx)) < cfg["label_noise_rate"]])
            y_fed[flip] = (y_fed[flip] + 1) % 10
        print(
            f"Noisy clients: {np.flatnonzero(noisy).tolist()} "
            f"(label shift probability {cfg['label_noise_rate']}, "
            f"{int((y_fed != y_train).sum())} labels changed)"
        )

    def pick(x, y, idx, augment=False):
        idx = torch.as_tensor(idx)
        return make_set(x[idx], y[idx], device, cfg["dataset"], augment)

    c0 = profile.client_cost(uniform_resource(cfg))
    print(
        f"Validation set: {len(val_indices)} samples, class counts = "
        f"{np.bincount(all_targets[val_indices], minlength=10).tolist()}"
    )
    print(
        f"Client data sizes: min={int(profile.data_size.min())}, "
        f"median={int(np.median(profile.data_size))}, "
        f"max={int(profile.data_size.max())}, aggregation: {cfg['aggregation']}"
    )
    print(
        f"Client costs at the uniform resource vector: min={c0.min():.2f}, "
        f"median={np.median(c0):.2f}, max={c0.max():.2f} (seconds)"
    )

    profile_df = pd.DataFrame(
        {
            "seed": seed,
            "client_id": np.arange(cfg["num_clients"]),
            "data_size": profile.data_size.astype(int),
            "omega": omega,
            "label_entropy": entropy,
            "noisy": noisy,
            "cpu_freq_ghz": profile.cpu_freq_ghz,
            "snr_ref_db": 10.0 * np.log10(profile.snr_ref),
            "compute_time": profile.compute_time,
            "comm_time_at_uniform_r": profile.comm_time(uniform_resource(cfg)),
            "client_cost_at_uniform_r": c0,
            "payload_mbits": profile.payload_mbits,
        }
    )
    return {
        "train": pick(x_train, y_fed, fed_indices, augment=cfg["augment"]),
        "partitions": [
            torch.as_tensor(np.asarray(idx), dtype=torch.long, device=device) for idx in partitions
        ],
        "omega": omega,
        "label_entropy": entropy,
        "noisy": noisy,
        "profile": profile,
        "profile_df": profile_df,
        "val": pick(x_train, y_train, val_indices),
        "test": pick(x_test, y_test, test_indices),
        "train_eval": pick(x_train, y_train, fed_indices[train_eval_indices]),
    }
