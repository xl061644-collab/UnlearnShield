"""Gradient Ascent unlearning, Unlearning Inversion Attack (UIA), and evaluation metrics."""

from collections import OrderedDict

import lpips
import torch
import torch.nn as nn
from pytorch_wavelets import DTCWTForward

from models import MetaMonkey


def compute_ga_unlearn(model, x_norm, y, lr=1e-4, local_steps=1):
    """Single-data-point Gradient Ascent (GA) unlearning."""
    loss_fn = nn.CrossEntropyLoss()
    patched = MetaMonkey(model)
    origin_params = OrderedDict((k, v.detach().clone()) for k, v in patched.nparameters.items())

    for _ in range(local_steps):
        outputs = patched(x_norm, patched.nparameters)
        loss = loss_fn(outputs, y).sum()
        grad = torch.autograd.grad(
            loss,
            patched.nparameters.values(),
            retain_graph=False,
            create_graph=False,
            only_inputs=True,
        )
        patched.nparameters = OrderedDict(
            (name, (param + lr * g).detach())
            for ((name, param), g) in zip(patched.nparameters.items(), grad)
        )

    with torch.no_grad():
        probs_u = torch.softmax(patched(x_norm, patched.nparameters), dim=1)

    diff_parm = OrderedDict(
        (name, (param - origin_params[name]).detach())
        for name, param in patched.nparameters.items()
    )
    return origin_params, diff_parm, probs_u


def total_variation(x):
    """Anisotropic total variation regularizer."""
    dx = torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:]))
    dy = torch.mean(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :]))
    return dx + dy


def run_uia_attack(
    model,
    target_diff,
    label,
    mean,
    std,
    device,
    max_iterations=2500,
    lr=0.04,
    tv_weight=1e-2,
    seed=0,
):
    """Cosine-distance Unlearning Inversion Attack (Eq. 1)."""
    model.eval()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    dm = torch.as_tensor(mean, device=device, dtype=torch.float).view(1, 3, 1, 1)
    ds = torch.as_tensor(std, device=device, dtype=torch.float).view(1, 3, 1, 1)
    loss_fn = nn.CrossEntropyLoss()

    target_flat = torch.cat([g.detach().reshape(-1) for g in target_diff]).to(device)
    target_norm = target_flat.norm() + 1e-12
    params = list(model.parameters())

    x_trial = torch.randn((1, 3, 32, 32), device=device, dtype=torch.float, requires_grad=True)
    optimizer = torch.optim.Adam([x_trial], lr=lr)
    milestones = [
        int(max_iterations // 2.667),
        int(max_iterations // 1.6),
        int(max_iterations // 1.142),
    ]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.5)

    for _ in range(max_iterations):
        x_trial.data.clamp_(0.0, 1.0)
        optimizer.zero_grad()
        model.zero_grad()
        x_norm = (x_trial - dm) / ds
        loss = loss_fn(model(x_norm), label)
        grad = torch.autograd.grad(loss, params, create_graph=True)
        trial_flat = torch.cat([g.reshape(-1) for g in grad])
        rec_loss = 1.0 - (trial_flat * target_flat).sum() / (trial_flat.norm() * target_norm + 1e-12)
        if tv_weight > 0:
            rec_loss = rec_loss + tv_weight * total_variation(x_trial)
        rec_loss.backward()
        x_trial.grad.sign_()
        optimizer.step()
        scheduler.step()

    x_trial.data.clamp_(0.0, 1.0)
    return x_trial.detach()


def cw_ssim(img_batch, ref_batch, scales=5, k_const=1e-6):
    """Complex-wavelet SSIM (CW-SSIM)."""
    xfm = DTCWTForward(J=scales, biort="near_sym_b", qshift="qshift_b", include_scale=True).to(
        device=img_batch.device, dtype=img_batch.dtype
    )
    img_coeffs = xfm(img_batch)
    ref_coeffs = xfm(ref_batch)

    ssim = 0.0
    for xs, ys in zip(img_coeffs[1], ref_coeffs[1]):
        if len(xs) > 0:
            xc = torch.view_as_complex(xs)
            yc = torch.view_as_complex(ys)
            conj_prod = (xc * yc.conj()).sum(dim=2).abs()
            sq_img = (xc * xc.conj()).abs().sum(dim=2)
            sq_ref = (yc * yc.conj()).abs().sum(dim=2)
            ssim_val = (2.0 * conj_prod + k_const) / (sq_img + sq_ref + k_const)
            ssim = ssim + ssim_val.mean(dim=[1, 2, 3])
    return float((ssim / scales).mean().item())


class PrivacyEvaluator:
    """Computes CW-SSIM and LPIPS (AlexNet) between reconstructed and ground-truth images."""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.lpips_scorer = lpips.LPIPS(net="alex", verbose=False).to(self.device)
        self.dm = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.ds = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def evaluate(self, recon, gt):
        rec_img = torch.clamp(recon.to(self.device) * self.ds + self.dm, 0.0, 1.0)
        gt_img = torch.clamp(gt.to(self.device) * self.ds + self.dm, 0.0, 1.0)
        ssim_val = cw_ssim(rec_img, gt_img, scales=5)
        lpips_val = float(self.lpips_scorer(rec_img, gt_img, normalize=True).mean().item())
        return {"ssim": ssim_val, "lpips": lpips_val}


@torch.no_grad()
def evaluate_utility(model, origin_params, diff_parm, perturbed_list, x_norm, probs_u, testloader, device):
    """Evaluate test-set accuracy (%) and forgetting output difference OutDiff (Eq. 7)."""
    patched = MetaMonkey(model)
    patched.nparameters = OrderedDict(
        (name, origin_params[name] + p)
        for name, p in zip(diff_parm.keys(), perturbed_list)
    )
    patched.eval()

    correct, total = 0, 0
    for inputs, labels in testloader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        preds = patched(inputs, patched.nparameters).argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    acc = 100.0 * correct / total
    probs_p = torch.softmax(patched(x_norm, patched.nparameters), dim=1)
    out_diff = float(torch.norm(probs_u - probs_p).item())
    return acc, out_diff
