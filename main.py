"""Main script to reproduce UnlearnShield vs. baselines on CIFAR-10 (ResNet18)."""

import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torchvision import transforms

from defenses import apply_defense
from models import build_resnet18
from uia_attack import PrivacyEvaluator, compute_ga_unlearn, evaluate_utility, run_uia_attack


def load_cifar10_testloader(data_dir, mean, std, batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )
    return torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )


def save_labeled_grid(vis_rows, sample_ids, defenses, out_path):
    """Save a paper-style labeled comparison grid (Fig. 2 / Fig. 3)."""
    cols = ["Original"] + defenses
    nrows = len(sample_ids)
    ncols = len(cols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.45, nrows * 1.65 + 0.45), dpi=200)
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, sid in enumerate(sample_ids):
        for c, col_name in enumerate(cols):
            ax = axes[r, c]
            img = vis_rows[sid][col_name].permute(1, 2, 0).numpy()
            ax.imshow(np.clip(img, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                title = "Ours (w/o AIM)" if col_name == "Ours_no_AIM" else col_name
                ax.set_title(title, fontsize=10, fontweight="bold" if col_name == "Ours" else "normal")
            if c == 0:
                ax.set_ylabel(f"ID {sid}", fontsize=9, rotation=90, labelpad=6)

    plt.tight_layout(pad=0.35)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="UnlearnShield CIFAR-10 ResNet18 Reproduction")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA GPU index")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--ckpt", type=str, default="checkpoints/resnet18_cifar10.pth", help="Model checkpoint path")
    parser.add_argument("--samples_file", type=str, default="data/forgetting_samples.pt", help="Saved forgetting samples")
    parser.add_argument("--cifar_dir", type=str, default="data/cifar10", help="CIFAR-10 testset directory")
    parser.add_argument("--sample_ids", type=str, default="24,122", help="Comma-separated sample IDs from samples_file")
    parser.add_argument(
        "--defenses",
        type=str,
        default="Baseline,DGP,Noise,Pruning,Soteria,Ours,Ours_no_AIM",
        help="Comma-separated defense names",
    )
    parser.add_argument("--ga_lr", type=float, default=1e-4, help="GA unlearning learning rate")
    parser.add_argument("--lambda1", type=float, default=0.5, help="Accuracy constraint weight (Eq. 8)")
    parser.add_argument("--lambda2", type=float, default=0.5, help="Forgetting consistency weight (Eq. 8)")
    parser.add_argument("--pert_lr", type=float, default=5e-6, help="Adam learning rate for UnlearnShield")
    parser.add_argument("--pert_steps", type=int, default=10, help="Optimization steps for UnlearnShield")
    parser.add_argument("--ig_iters", type=int, default=2500, help="UIA (IG) reconstruction iterations")
    parser.add_argument("--ig_lr", type=float, default=0.04, help="UIA (IG) learning rate")
    parser.add_argument("--ig_tv", type=float, default=1e-2, help="UIA (IG) TV regularization weight")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # Load saved forgetting samples and dataset statistics
    sample_bundle = torch.load(args.samples_file, map_location="cpu")
    mean = sample_bundle["mean"]
    std = sample_bundle["std"]
    normalizer = transforms.Normalize(mean, std)
    sample_ids = [int(s.strip()) for s in args.sample_ids.split(",") if s.strip()]
    defenses = [d.strip() for d in args.defenses.split(",") if d.strip()]

    # Load CIFAR-10 test set and model checkpoint
    testloader = load_cifar10_testloader(args.cifar_dir, mean, std)
    model = build_resnet18(num_classes=10)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.to(device).eval()

    privacy_eval = PrivacyEvaluator(device="cpu")
    rows = []
    vis_rows = {}

    for sid in sample_ids:
        entry = sample_bundle["samples"][sid]
        x_raw = entry["image"].unsqueeze(0).to(device)
        y = torch.tensor([entry["label"]], dtype=torch.long, device=device)
        x_norm = normalizer(x_raw)

        origin_params, diff_parm, probs_u = compute_ga_unlearn(model, x_norm, y, lr=args.ga_lr, local_steps=1)
        vis_rows[sid] = {"Original": x_raw[0].detach().cpu().clamp(0.0, 1.0)}
        print(f"\n>>> Sample ID={sid} ({entry['class_name']})", flush=True)

        for defense_name in defenses:
            torch.manual_seed(args.seed + sid * 100)
            torch.cuda.manual_seed_all(args.seed + sid * 100)

            perturbed_diff, comp_time, cos_sim = apply_defense(
                defense_name,
                model,
                origin_params,
                diff_parm,
                x_raw,
                x_norm,
                probs_u,
                lambda1=args.lambda1,
                lambda2=args.lambda2,
                pert_lr=args.pert_lr,
                pert_steps=args.pert_steps,
            )
            acc, out_diff = evaluate_utility(
                model, origin_params, diff_parm, perturbed_diff, x_norm, probs_u, testloader, device
            )

            t_atk = time.perf_counter()
            recon = run_uia_attack(
                model,
                perturbed_diff,
                y,
                mean,
                std,
                device,
                max_iterations=args.ig_iters,
                lr=args.ig_lr,
                tv_weight=args.ig_tv,
                seed=args.seed + sid,
            )
            atk_time = time.perf_counter() - t_atk

            metrics = privacy_eval.evaluate(recon.cpu(), x_raw.cpu())
            vis_rows[sid][defense_name] = recon[0].detach().cpu().clamp(0.0, 1.0)

            row = {
                "sample_id": sid,
                "class_name": entry["class_name"],
                "defense": defense_name,
                "ssim": metrics["ssim"],
                "lpips": metrics["lpips"],
                "acc": acc,
                "out_diff": out_diff,
                "cos_sim": cos_sim,
                "comp_time": comp_time,
                "atk_time": atk_time,
            }
            rows.append(row)
            print(
                f"  {defense_name:11s} | SSIM={metrics['ssim']:.4f} | LPIPS={metrics['lpips']:.4f} | "
                f"Acc={acc:.3f}% | OutDiff={out_diff:.4f} | Cos={cos_sim:+.4f} | "
                f"DefTime={comp_time:.3f}s | AtkTime={atk_time:.1f}s",
                flush=True,
            )

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    print("\n================ MEAN SUMMARY ================")
    print(f"{'Method':12s} | {'SSIM':>8s} | {'LPIPS':>8s} | {'Acc(%)':>8s} | {'OutDiff':>8s} | {'Cos':>8s} | {'Time(s)':>8s}")
    print("-" * 76)
    for d in defenses:
        d_rows = [r for r in rows if r["defense"] == d]
        summary[d] = {
            "ssim": float(np.mean([r["ssim"] for r in d_rows])),
            "lpips": float(np.mean([r["lpips"] for r in d_rows])),
            "acc": float(np.mean([r["acc"] for r in d_rows])),
            "out_diff": float(np.mean([r["out_diff"] for r in d_rows])),
            "cos_sim": float(np.mean([r["cos_sim"] for r in d_rows])),
            "comp_time": float(np.mean([r["comp_time"] for r in d_rows])),
        }
        s = summary[d]
        print(
            f"{d:12s} | {s['ssim']:8.4f} | {s['lpips']:8.4f} | {s['acc']:8.3f} | "
            f"{s['out_diff']:8.4f} | {s['cos_sim']:+8.4f} | {s['comp_time']:8.4f}"
        )

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({"args": vars(args), "summary": summary}, f, indent=2)

    fig_path = os.path.join(args.out_dir, "visual_comparison.png")
    torch.save(vis_rows, os.path.join(args.out_dir, "vis_tensors.pt"))
    save_labeled_grid(vis_rows, sample_ids, defenses, fig_path)
    print(f"\nSaved results to {csv_path} and visual grid to {fig_path}")


if __name__ == "__main__":
    main()
