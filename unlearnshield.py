"""UnlearnShield: Post-processing defense against Unlearning Inversion Attacks (UIA)."""

import time
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import MetaMonkey


def unlearnshield_defense(
    model,
    origin_params,
    diff_parm,
    x_norm,
    probs_u,
    lambda1=0.5,
    lambda2=0.5,
    perturbation_lr=5e-6,
    perturbation_steps=10,
    use_aim=True,
    no_aim_sigma=0.01,
):
    """Apply UnlearnShield perturbation to DiffParm (Delta = theta_u - theta_o).

    Optimizes perturbation delta using:
        L_total = L_privacy + lambda1 * L_acc + lambda2 * L_forget
    where:
        - L_privacy = 1 + cos(Delta, Delta + delta)                     [Eq. 3]
        - AIM init: delta ~ N(0, sigma^2), sigma = mean(|Delta|)        [Eq. 4]
        - L_acc     = ||delta||_2^2                                     [Eq. 5]
        - L_forget  = ||f_{theta_u}(x) - f_{theta_u'}(x)||_2            [Eq. 7]

    Returns:
        perturbed_diff (list[Tensor]): Perturbed parameter difference Delta* = Delta + delta.
        elapsed (float): Defense computation time in seconds.
        final_cos (float): Cosine similarity between original Delta and perturbed Delta*.
    """
    t0 = time.perf_counter()
    patched_next = MetaMonkey(model)
    param_names = list(diff_parm.keys())
    delta_list = [diff_parm[k].detach() for k in param_names]
    orig_flat = torch.cat([d.view(-1) for d in delta_list])

    # Amplitude-based Initialization Module (AIM, Eq. 4) vs. fixed Gaussian ablation (Sec. 4.3)
    if use_aim:
        sigma = orig_flat.abs().mean()
        noise = [nn.Parameter(torch.randn_like(d) * sigma) for d in delta_list]
    else:
        noise = [nn.Parameter(torch.randn_like(d) * no_aim_sigma) for d in delta_list]

    optimizer = torch.optim.Adam(noise, lr=perturbation_lr)
    probs_u_det = probs_u.detach()

    for _ in range(perturbation_steps):
        optimizer.zero_grad()
        perturbed_list = [d + n for d, n in zip(delta_list, noise)]
        pert_flat = torch.cat([p.view(-1) for p in perturbed_list])

        # Privacy loss in cosine space (Eq. 3)
        l_privacy = 1.0 + F.cosine_similarity(orig_flat.unsqueeze(0), pert_flat.unsqueeze(0)).squeeze()

        # Accuracy-preserving magnitude constraint (Eq. 5)
        l_acc = (pert_flat - orig_flat).pow(2).sum()

        # Forgetting consistency loss (Eq. 7)
        patched_next.nparameters = OrderedDict(
            (name, origin_params[name] + p)
            for name, p in zip(param_names, perturbed_list)
        )
        outputs_p = patched_next(x_norm, patched_next.nparameters)
        probs_p = torch.softmax(outputs_p, dim=1)
        l_forget = torch.norm(probs_u_det - probs_p)

        loss = l_privacy + lambda1 * l_acc + lambda2 * l_forget
        loss.backward()
        optimizer.step()

    final_perturbed = [(d + n).detach() for d, n in zip(delta_list, noise)]
    elapsed = time.perf_counter() - t0
    final_cos = F.cosine_similarity(
        orig_flat.unsqueeze(0),
        torch.cat([p.view(-1) for p in final_perturbed]).unsqueeze(0),
    ).item()
    return final_perturbed, elapsed, final_cos
