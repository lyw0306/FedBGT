"""Local optimization and validation feedback."""

import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from .data import get_batch


def clone_state(model):
    return OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())


def state_add(a, b, alpha=1.0):
    return OrderedDict((k, a[k] + alpha * b[k]) for k in a.keys())


def state_sub(a, b):
    return OrderedDict((k, a[k] - b[k]) for k in a.keys())


def state_weighted_sum(states, weights):
    return OrderedDict(
        (k, sum(float(w) * s[k] for s, w in zip(states, weights))) for k in states[0].keys()
    )


def state_average(states, weights):
    weights = np.asarray(weights, dtype=np.float64)
    return state_weighted_sum(states, weights / np.sum(weights))


def state_to_vector(state):
    return torch.cat([v.reshape(-1).float() for v in state.values()])


def client_lr_at(rnd, cfg):
    eta = cfg["client_lr"]
    if cfg["lr_schedule"] == "constant":
        return eta
    warm = min(cfg["lr_warmup_rounds"], cfg["rounds"])
    if rnd <= warm:
        return eta * (0.2 + 0.8 * rnd / warm)
    progress = min((rnd - warm) / max(cfg["rounds"] - warm, 1), 1.0)
    floor = cfg["lr_min_ratio"] * eta
    return floor + (eta - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def local_batches(indices, cfg):
    """Reshuffle after each pass and keep the last, possibly short, batch."""
    n, bs = len(indices), cfg["batch_size"]
    batches, perm, pos = [], None, n
    for _ in range(cfg["local_steps"]):
        if pos >= n:
            perm, pos = indices[torch.randperm(n, device=indices.device)], 0
        batches.append(perm[pos : pos + bs])
        pos += bs
    return batches


def local_train(model, global_state, train, indices, lr, cfg, grad_stats=False):
    """Return the model update, mean loss and optional gradient variance for DELTA."""
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
        nesterov=cfg["nesterov"],
    )
    loss_sum, grad_sum, grad_sq = 0.0, None, 0.0

    for idx in local_batches(indices, cfg):
        x, y = get_batch(train, idx, training=True)
        optimizer.zero_grad(set_to_none=True)
        # Only local training uses mixed precision.
        with torch.autocast(
            device_type=x.device.type, dtype=torch.bfloat16, enabled=cfg["amp_bf16"]
        ):
            loss = F.cross_entropy(model(x), y)
        loss.backward()
        if grad_stats:
            g = torch.cat([q.grad.reshape(-1) for q in model.parameters()])
            grad_sum = g.clone() if grad_sum is None else grad_sum + g
            grad_sq = grad_sq + torch.dot(g, g)
        if cfg["grad_clip"] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        loss_sum = loss_sum + loss.detach()

    q = cfg["local_steps"]
    grad_var = np.nan
    if grad_stats:
        mean_g = grad_sum / q
        grad_var = max(float(grad_sq) / q - float(torch.dot(mean_g, mean_g)), 0.0)
    delta = OrderedDict((k, v.detach() - global_state[k]) for k, v in model.state_dict().items())
    return delta, float(loss_sum) / q, grad_var


@torch.no_grad()
def evaluate(model, state, data, cfg):
    model.load_state_dict(state)
    model.eval()
    n, bs = len(data["y"]), cfg["eval_batch_size"]
    total_loss, correct = 0.0, 0
    for start in range(0, n, bs):
        x, y = get_batch(data, slice(start, start + bs))
        logits = model(x)
        total_loss = total_loss + F.cross_entropy(logits, y, reduction="sum")
        correct = correct + (logits.argmax(dim=1) == y).sum()
    return float(total_loss) / n, float(correct) / n


def validation_gradient(model, state, val, cfg):
    model.load_state_dict(state)
    model.eval()
    model.zero_grad(set_to_none=True)
    n, bs = len(val["y"]), cfg["eval_batch_size"]
    for start in range(0, n, bs):
        x, y = get_batch(val, slice(start, start + bs))
        (F.cross_entropy(model(x), y, reduction="sum") / n).backward()
    return OrderedDict((k, q.grad.detach().clone()) for k, q in model.named_parameters())


@torch.no_grad()
def crn_feedback(model, z_state, y_state, train, indices, cfg):
    """Evaluate both states on the same examples without augmentation."""
    n, m_fb = len(indices), int(cfg["lite_feedback_m"])
    if n >= m_fb:
        pos = torch.randperm(n, device=indices.device)[:m_fb]
    else:
        pos = torch.randint(n, (m_fb,), device=indices.device)
    x, y = get_batch(train, indices[pos])
    model.eval()
    model.load_state_dict(y_state)
    loss_y = F.cross_entropy(model(x), y)
    model.load_state_dict(z_state)
    loss_z = F.cross_entropy(model(x), y)
    return float(loss_y), float(loss_z)


@torch.no_grad()
def initial_local_losses(model, state, train, partitions, cfg):
    model.load_state_dict(state)
    model.eval()
    losses = []
    for idx in partitions:
        x, y = get_batch(
            train, idx[torch.randperm(len(idx), device=idx.device)[: cfg["batch_size"]]]
        )
        losses.append(float(F.cross_entropy(model(x), y)))
    return np.array(losses)
