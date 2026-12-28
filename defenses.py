"""Baseline perturbation-based gradient privacy defenses for comparison."""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from unlearnshield import unlearnshield_defense


def defense_dgp(diff_list, k1=95, k2=75):
    """Dual Gradient Pruning (DGP, AAAI'24)."""
    device = diff_list[0].device
    out = []
    for g in diff_list:
        arr = g.detach().cpu().numpy()
        flat = np.abs(arr.flatten())
        t1 = np.percentile(flat, k1)
        t2 = np.percentile(flat, k2)
        pruned = np.where(np.abs(arr) > t1, 0.0, arr)
        pruned = np.where(np.abs(pruned) < t2, 0.0, pruned)
        out.append(torch.tensor(pruned, dtype=g.dtype, device=device))
    return out


def defense_noise(diff_list, sigma=0.1, seed=1):
    """Gaussian Noise injection (std=0.1)."""
    device = diff_list[0].device
    out = []
    for g in diff_list:
        rng = np.random.RandomState(seed)
        arr = g.detach().cpu().numpy().copy()
        arr = arr + rng.normal(0.0, sigma, size=arr.shape)
        out.append(torch.tensor(arr, dtype=g.dtype, device=device))
    return out


def defense_pruning(diff_list, prune_rate=90):
    """Magnitude-based Top-K Pruning (prunes bottom prune_rate% entries)."""
    device = diff_list[0].device
    out = []
    for g in diff_list:
        arr = g.detach().cpu().numpy()
        thresh = np.percentile(np.abs(arr.flatten()), prune_rate)
        pruned = np.where(np.abs(arr) < thresh, 0.0, arr)
        out.append(torch.tensor(pruned, dtype=g.dtype, device=device))
    return out


def defense_soteria(diff_list, model, x_raw, pruning_rate=90):
    """Soteria representation-layer pruning defense (CVPR'21) for ResNet18."""
    device = diff_list[0].device
    gt_data = x_raw.detach().clone().to(device)
    gt_data.requires_grad_(True)

    activation = {}

    def hook_fn(_module, inp, _out):
        activation["flatten"] = inp[0]

    handle = model.fc.register_forward_hook(hook_fn)
    model.eval()
    _ = model(gt_data)
    feature_graph = activation["flatten"]

    deviation_target = torch.zeros_like(feature_graph)
    deviation_x_norm = torch.zeros_like(feature_graph)
    for f_idx in range(deviation_x_norm.size(1)):
        deviation_target[:, f_idx] = 1.0
        feature_graph.backward(deviation_target, retain_graph=True)
        grad_x = gt_data.grad.data
        deviation_x_norm[:, f_idx] = torch.norm(grad_x.view(grad_x.size(0), -1), dim=1) / (
            feature_graph.data[:, f_idx] + 1e-10
        )
        model.zero_grad()
        gt_data.grad.data.zero_()
        deviation_target[:, f_idx] = 0.0

    handle.remove()

    dev_sum = deviation_x_norm.sum(dim=0).detach().cpu().numpy()
    thresh = np.percentile(dev_sum.flatten(), pruning_rate)
    mask = np.where(np.abs(dev_sum) < thresh, 0.0, 1.0).astype(np.float32)

    out = [g.detach().clone() for g in diff_list]
    out[-2] = out[-2] * torch.tensor(mask, dtype=out[-2].dtype, device=device)
    return out


def apply_defense(
    defense_name,
    model,
    origin_params,
    diff_parm,
    x_raw,
    x_norm,
    probs_u,
    lambda1=0.5,
    lambda2=0.5,
    pert_lr=5e-6,
    pert_steps=10,
):
    """Dispatch any defense method and return (perturbed_diff, comp_time, cos_sim)."""
    delta_list = [v.detach().clone() for v in diff_parm.values()]
    orig_flat = torch.cat([d.view(-1) for d in delta_list])

    if defense_name == "Baseline":
        return delta_list, 0.0, 1.0

    if defense_name == "Ours":
        return unlearnshield_defense(
            model,
            origin_params,
            diff_parm,
            x_norm,
            probs_u,
            lambda1=lambda1,
            lambda2=lambda2,
            perturbation_lr=pert_lr,
            perturbation_steps=pert_steps,
            use_aim=True,
        )

    if defense_name == "Ours_no_AIM":
        return unlearnshield_defense(
            model,
            origin_params,
            diff_parm,
            x_norm,
            probs_u,
            lambda1=lambda1,
            lambda2=lambda2,
            perturbation_lr=pert_lr,
            perturbation_steps=pert_steps,
            use_aim=False,
            no_aim_sigma=0.01,
        )

    t0 = time.perf_counter()
    if defense_name == "DGP":
        pert = defense_dgp(copy.deepcopy(delta_list))
    elif defense_name == "Noise":
        pert = defense_noise(copy.deepcopy(delta_list), sigma=0.1)
    elif defense_name == "Pruning":
        pert = defense_pruning(copy.deepcopy(delta_list), prune_rate=90)
    elif defense_name == "Soteria":
        pert = defense_soteria(copy.deepcopy(delta_list), model, x_raw, pruning_rate=90)
    else:
        raise ValueError(f"Unknown defense: {defense_name}")

    elapsed = time.perf_counter() - t0
    pert = [p.detach() for p in pert]
    final_cos = F.cosine_similarity(
        orig_flat.unsqueeze(0),
        torch.cat([p.view(-1) for p in pert]).unsqueeze(0),
    ).item()
    return pert, elapsed, final_cos
