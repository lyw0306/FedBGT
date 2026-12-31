"""Federated training and policy updates for the image classification experiments."""

import time
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch

from .client import (
    client_lr_at,
    clone_state,
    crn_feedback,
    evaluate,
    initial_local_losses,
    local_train,
    state_add,
    state_average,
    state_sub,
    state_to_vector,
    state_weighted_sum,
    validation_gradient,
)
from .data import get_device, set_seed
from .metrics import target_column
from .models import build_model
from .policy import (
    baseline_policy,
    cost_surrogate,
    effective_v,
    full_spec,
    known_part_init,
    lite_policy_step,
    participation_variance,
    resource_step,
    round_overhead,
)
from .sampling import participation_entropy, sample_clients, uniform_policy, uniform_resource


def policy_signal(feedback, infl, local_feedback, stats, cfg):
    if feedback == "none":
        # Keep the two loss evaluations and their cost in the matched control.
        return 0.0
    if feedback == "local_loss":
        # Match the scale of the local-loss proxy to the influence scores.
        mom = cfg["v_ema_momentum"]
        for key, value in (("scale_infl", abs(infl)), ("scale_loss", local_feedback)):
            old = stats[key]
            stats[key] = value if np.isnan(old) else mom * old + (1 - mom) * value
        return -stats["scale_infl"] / max(stats["scale_loss"], 1e-12) * local_feedback
    if feedback == "influence":
        return infl
    raise ValueError(f"Unknown feedback: {feedback}")


def aggregate(deltas, selected, omega, p_now, memory, rnd, cfg):
    update = state_weighted_sum(deltas, omega[selected] / np.sum(omega[selected]))
    if memory is not None and rnd > cfg["memory_warmup_rounds"]:
        # Normalize the policy weights over clients with a stored update.
        seen = [i for i, delta in enumerate(memory) if delta is not None]
        stored = state_average([memory[i] for i in seen], p_now[seen] * omega[seen])
        mix = cfg["memory_mix"] * min(
            1.0, (rnd - cfg["memory_warmup_rounds"]) / cfg["memory_ramp_rounds"]
        )
        update = state_add(update, state_sub(stored, update), mix)
    return update


def validation_step(model, global_state, val, cfg):
    g_val = validation_gradient(model, global_state, val, cfg)
    step = cfg["lite_tau"] / cfg["lite_lambda"]
    return OrderedDict(
        (k, v - step * g_val[k]) if k in g_val else (k, v.clone()) for k, v in global_state.items()
    )


def initial_stats(rule, model, global_state, setup, cfg):
    n = cfg["num_clients"]
    stats = {
        "seen": np.zeros(n, dtype=bool),
        "loss_ema": np.full(n, np.nan),
        "val_util": np.full(n, np.nan),
        "grad_var": np.full(n, np.nan),
        "bias_delta": np.zeros((n, 10)),
        "v_est": np.full(n, np.nan),
        "scale_infl": np.nan,
        "scale_loss": np.nan,
        "fb_baseline": np.nan,
    }
    if rule in ["poc", "oort"]:
        stats["loss_ema"] = initial_local_losses(
            model, global_state, setup["train"], setup["partitions"], cfg
        )
    if rule == "delta":
        stats["last_grad"] = torch.zeros(
            (n, state_to_vector(global_state).numel()), device=get_device(cfg)
        )
    return stats


def update_participation(p_now, r_now, selected, signals, baseline, stats, beta, profile, cfg):
    signals = np.array(signals)
    centered = signals - baseline
    mom = cfg["v_ema_momentum"]
    # Lite-VR includes the current feedback in its second-moment estimate.
    for cid, val_sig in zip(selected, centered):
        old = stats["v_est"][cid]
        stats["v_est"][cid] = val_sig**2 if np.isnan(old) else mom * old + (1 - mom) * val_sig**2
    p, norms = lite_policy_step(
        p_now, r_now, selected, centered, effective_v(stats["v_est"], cfg), beta, profile, cfg
    )
    norms["feedback_baseline"] = baseline
    if cfg["lite_baseline"]:
        old = stats["fb_baseline"]
        stats["fb_baseline"] = (
            signals.mean() if np.isnan(old) else mom * old + (1 - mom) * signals.mean()
        )
    return p, norms


def run_one_method(method, spec, seed, cfg, setup, tag=None):
    """Run a single policy from the common split and model initialization."""
    spec = full_spec(spec, cfg)
    tag = {} if tag is None else tag
    run = {**tag, "seed": seed, "method": method}
    rule, is_lite = spec["rule"], spec["rule"] == "lite"
    n, m = cfg["num_clients"], cfg["participation_budget"]
    profile, partitions, train, val = (
        setup["profile"],
        setup["partitions"],
        setup["train"],
        setup["val"],
    )
    omega = setup["omega"]
    overhead = round_overhead(spec, cfg)
    start_time = time.time()

    set_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    model = build_model(cfg["dataset"]).to(get_device(cfg))
    global_state = clone_state(model)
    p, r = uniform_policy(cfg), uniform_resource(cfg)
    if is_lite and cfg["lite_init"] == "cost_fair":
        p = known_part_init(r, profile, cfg, spec["beta"])

    stats = initial_stats(rule, model, global_state, setup, cfg)
    memory = [None] * n if spec["use_memory"] else None
    bias_key = [k for k in global_state.keys() if k.endswith("bias")][-1]

    cumulative_cost = 0.0
    traj_rows, client_rows, history_rows = [], [], []
    noisy = setup["noisy"]
    noisy_hits, num_selected = 0, 0

    for rnd in range(1, cfg["rounds"] + 1):
        p_now, r_now = p.copy(), r.copy()
        cost_now = profile.client_cost(r_now)
        lr = client_lr_at(rnd, cfg)
        # The baseline must be fixed before drawing this round's clients.
        use_baseline = is_lite and cfg["lite_baseline"] and not np.isnan(stats["fb_baseline"])
        b_k = stats["fb_baseline"] if use_baseline else 0.0

        selected = sample_clients(p_now, rng)
        noisy_hits += int(np.sum(noisy[selected]))
        num_selected += len(selected)
        if is_lite:
            y_tilde = validation_step(model, global_state, val, cfg)
        if rule == "valoort":
            val_loss_z, _ = evaluate(model, global_state, val, cfg)

        deltas, signals = [], []
        for order, cid in enumerate(selected):
            infl, signal, improvement = np.nan, np.nan, np.nan
            if is_lite:
                loss_y, loss_z = crn_feedback(
                    model, global_state, y_tilde, train, partitions[cid], cfg
                )
                infl = cfg["lite_lambda"] * omega[cid] * (loss_y - loss_z)
                signal = policy_signal(spec["feedback"], infl, omega[cid] * loss_z, stats, cfg)
                signals.append(signal)

            delta, local_loss, grad_var = local_train(
                model, global_state, train, partitions[cid], lr, cfg, grad_stats=(rule == "delta")
            )
            deltas.append(delta)
            stats["seen"][cid] = True
            if memory is not None:
                memory[cid] = delta
            if rule in ["poc", "oort"]:
                mom = cfg["loss_ema_momentum"]
                stats["loss_ema"][cid] = mom * stats["loss_ema"][cid] + (1 - mom) * local_loss
            if rule == "delta":
                stats["last_grad"][cid] = state_to_vector(delta) / (-lr * cfg["local_steps"])
                stats["grad_var"][cid] = grad_var
            if rule == "hics":
                stats["bias_delta"][cid] = delta[bias_key].cpu().numpy()
            if rule == "valoort":
                improvement = (
                    val_loss_z - evaluate(model, state_add(global_state, delta), val, cfg)[0]
                )
                old = stats["val_util"][cid]
                mom = cfg["valoort_ema_momentum"]
                stats["val_util"][cid] = (
                    improvement if np.isnan(old) else mom * old + (1 - mom) * improvement
                )

            if cfg["save_diagnostics"]:
                client_rows.append(
                    {
                        **run,
                        "round": rnd,
                        "order": order,
                        "client_id": int(cid),
                        "p_i": float(p_now[cid]),
                        "r_i": float(r_now[cid]),
                        "omega_i": float(omega[cid]),
                        "client_cost": float(cost_now[cid]),
                        "local_loss": local_loss,
                        "influence_feedback": infl,
                        "feedback_used": signal,
                        "ipw_term": (signal - b_k) / (m * p_now[cid]) if is_lite else np.nan,
                        "val_improvement": improvement,
                    }
                )

        update = aggregate(deltas, selected, omega, p_now, memory, rnd, cfg)
        if not torch.isfinite(state_to_vector(update)).all():
            raise RuntimeError(
                f"[seed={seed}][{method}] training diverged (NaN/Inf update) at round {rnd}."
            )
        global_state = state_add(global_state, update, cfg["server_lr"])

        round_cost = profile.round_cost(selected, r_now, overhead)
        cumulative_cost += round_cost

        if is_lite:
            p, norms = update_participation(
                p_now, r_now, selected, signals, b_k, stats, spec["beta"], profile, cfg
            )
        else:
            norms = {}
            p = baseline_policy(rule, stats, cost_now, rnd, rng, cfg)
        r = r_now
        if spec["update_resource"]:
            r, norms["q_r_norm"] = resource_step(p_now, r_now, profile, cfg)

        v_log = effective_v(stats["v_est"], cfg)
        history_rows.append(
            {
                **run,
                "round": rnd,
                "client_lr": lr,
                "cumulative_system_cost": cumulative_cost,
                "round_cost": round_cost,
                "C_bar": cost_surrogate(p_now, cost_now, cfg["nu"]),
                "p_min": float(p.min()),
                "p_max": float(p.max()),
                "p_std": float(p.std()),
                "p_entropy": participation_entropy(p),
                "r_min": float(r.min()),
                "r_max": float(r.max()),
                "V_p": participation_variance(p, v_log, m),
                **norms,
                "selected_clients": ",".join(str(int(c)) for c in selected),
            }
        )

        if rnd == 1 or rnd % cfg["eval_every"] == 0 or rnd == cfg["rounds"]:
            _, train_acc = evaluate(model, global_state, setup["train_eval"], cfg)
            val_loss, _ = evaluate(model, global_state, val, cfg)
            test_loss, test_acc = evaluate(model, global_state, setup["test"], cfg)
            traj_rows.append(
                {
                    **run,
                    "round": rnd,
                    "cumulative_system_cost": cumulative_cost,
                    "test_acc": test_acc,
                    "test_loss": test_loss,
                    "val_loss": val_loss,
                    "train_eval_acc": train_acc,
                    "C_bar": history_rows[-1]["C_bar"],
                    "p_std": float(p.std()),
                    "V_p": history_rows[-1]["V_p"],
                }
            )
            if rnd == 1 or rnd % cfg["print_every"] == 0 or rnd == cfg["rounds"]:
                info = ""
                if is_lite:
                    info = (
                        f", |q_infl|={norms['q_infl_norm']:.2e}, "
                        f"|q_cost|={norms['q_cost_norm']:.2e}, "
                        f"|q_fair|={norms['q_fair_norm']:.2e}"
                    )
                print(
                    f"[seed={seed}][{method}] round={rnd:03d}, cost={cumulative_cost:.1f}, "
                    f"acc={test_acc:.4f}, val={val_loss:.4f}, p_std={p.std():.4f}{info}"
                )

    traj = pd.DataFrame(traj_rows)

    def cost_to(acc):
        hit = traj.loc[traj["test_acc"] >= acc, "cumulative_system_cost"]
        return float(hit.iloc[0]) if len(hit) > 0 else np.nan

    final_cost = profile.client_cost(r)
    run_time = (time.time() - start_time) / 60.0
    summary = {
        **run,
        "beta_mult": spec["beta_mult"],
        "beta": spec["beta"],
        "final_test_acc": float(traj["test_acc"].iloc[-1]),
        "final_test_loss": float(traj["test_loss"].iloc[-1]),
        "total_system_cost": cumulative_cost,
        "target_acc": cfg["target_acc"],
        "cost_to_target": cost_to(cfg["target_acc"]),
        **{target_column(a): cost_to(a) for a in cfg["extra_target_accs"]},
        "final_C_bar": cost_surrogate(p, final_cost, cfg["nu"]),
        "final_p_std": float(p.std()),
        "final_p_min": float(p.min()),
        "final_V_p": participation_variance(p, effective_v(stats["v_est"], cfg), m),
        "noisy_selection_share": noisy_hits / num_selected if noisy.any() else np.nan,
        "final_noisy_p_mass": float(p[noisy].sum()) / m if noisy.any() else np.nan,
        "run_time_min": run_time,
    }
    policy = pd.DataFrame(
        {
            **run,
            "client_id": np.arange(n),
            "p_i": p,
            "r_i": r,
            "client_cost": final_cost,
            "compute_time": profile.compute_time,
            "comm_time": profile.comm_time(r),
            "data_size": profile.data_size.astype(int),
            "omega": omega,
            "label_entropy": setup["label_entropy"],
            "noisy": noisy,
            "v_i": effective_v(stats["v_est"], cfg) if is_lite else np.nan,
            "loss_ema": stats["loss_ema"],
            "val_util": stats["val_util"],
            "grad_var": stats["grad_var"],
        }
    )
    ctt = summary["cost_to_target"]
    name = " / ".join([*tag.values(), method])
    print(
        f"[seed={seed}][{name}] done: final acc={summary['final_test_acc']:.4f}, "
        f"cost to {100 * cfg['target_acc']:g}%={'not reached' if np.isnan(ctt) else f'{ctt:.1f}'}, "
        f"total cost={cumulative_cost:.1f}, final p_std={p.std():.4f}, time={run_time:.1f} min"
    )
    return summary, traj, policy, pd.DataFrame(client_rows), pd.DataFrame(history_rows)
