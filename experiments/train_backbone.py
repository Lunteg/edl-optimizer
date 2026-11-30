"""
Train an evidential (EDL) or plain cross-entropy backbone on CIFAR-10
=====================================================================
The manuscripts assume an *evidential* network: the head outputs
non-negative evidence ``e_k >= 0``, the Dirichlet parameters are
``alpha_k = e_k + 1`` and the predictive distribution is ``alpha / S``.
The bundled ``cifar10_resnet18.pth`` is a plain cross-entropy model, so the
post-hoc toolkit was piloted on a backbone whose softmax is already
informative.  This script produces the missing backbone, and a
cross-entropy twin with the *same trunk* so the comparison isolates the
effect of the evidential objective.

EDL loss (Sensoy et al., NeurIPS 2018, Type-II MLE + KL annealing):

    L = sum_k y_k [psi(S) - psi(alpha_k)]
        + lam_t * KL(Dir(alpha_tilde) || Dir(1))

with ``alpha_tilde = y + (1 - y) * alpha`` and ``lam_t = min(1, t / T_anneal)``.

Notes
-----
* CPU only: this machine's MPS backend aborts inside ``_mps_linear`` even
  for a single ``nn.Linear``, and a ResNet-18 needs ~16 min per epoch on
  the CPU.  ``--arch cnn64`` (0.56M parameters) runs at ~2.8 min/epoch,
  which is what makes the pilot feasible locally.
* ``--arch resnet18`` reproduces the architecture of the bundled
  checkpoint and is meant for machines with a working GPU.

Usage
-----
    python experiments/train_backbone.py --objective edl --arch cnn64 --epochs 20
    python experiments/train_backbone.py --objective ce  --arch cnn64 --epochs 20
    python experiments/train_backbone.py --epochs 1 --subset 2000      # smoke test
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.utils import set_global_seed  # noqa: E402

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)


class SmallCNN(nn.Module):
    """Four-convolution trunk for 32x32 inputs (~0.56M parameters at width 64).

    Parameters
    ----------
    width : int, optional
        Base number of channels (default: 64).
    """

    def __init__(self, width: int = 64):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
            nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1, bias=False), nn.BatchNorm2d(2 * w),
            nn.ReLU(),
            nn.Conv2d(2 * w, 2 * w, 3, padding=1, bias=False),
            nn.BatchNorm2d(2 * w), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * w, 4 * w, 3, padding=1, bias=False),
            nn.BatchNorm2d(4 * w), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        """Return the flattened feature vector ``(N, 4 * width)``."""
        return self.features(x).flatten(1)


class ResNetTrunk(nn.Module):
    """ResNet-18 adapted to 32x32 inputs (the bundled checkpoint's trunk)."""

    def __init__(self):
        super().__init__()
        net = torchvision.models.resnet18(weights=None, num_classes=10)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        self.features = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.layer1, net.layer2,
            net.layer3, net.layer4, net.avgpool,
        )

    def forward(self, x):
        """Return the pooled feature vector ``(N, 512)``."""
        return self.features(x).flatten(1)


class Backbone(nn.Module):
    """Trunk plus one linear head, evidential (ReLU) or plain (logits).

    Parameters
    ----------
    arch : str, optional
        ``cnn64`` (default) or ``resnet18``.
    K : int, optional
        Number of classes (default: 10).
    evidential : bool, optional
        If True the head output is passed through ``ReLU`` and interpreted
        as evidence (default: True).
    """

    def __init__(self, arch: str = "cnn64", K: int = 10, evidential: bool = True):
        super().__init__()
        if arch == "cnn64":
            self.trunk = SmallCNN(64)
            in_features = 256
        elif arch == "resnet18":
            self.trunk = ResNetTrunk()
            in_features = 512
        else:
            raise ValueError(f"unknown arch: {arch}")
        self.head = nn.Linear(in_features, K)
        self.evidential = evidential

    def forward(self, x):
        """Return ``(output, alpha)``; ``alpha`` is ``None`` for the CE head."""
        out = self.head(self.trunk(x))
        if not self.evidential:
            return out, None
        evidence = nn.functional.relu(out)
        return evidence, evidence + 1.0


def kl_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha) || Dir(1, ..., 1)) per sample."""
    K = alpha.shape[1]
    S = alpha.sum(dim=1, keepdim=True)
    return (
        torch.lgamma(S).squeeze(1)
        - torch.lgamma(alpha).sum(dim=1)
        - math.lgamma(K)
        + ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1)
    )


def edl_loss(alpha, target_onehot, epoch, anneal_epochs):
    """Type-II MLE loss with KL annealing (Sensoy et al., Eq. 5)."""
    S = alpha.sum(dim=1, keepdim=True)
    nll = (target_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1).mean()
    alpha_tilde = target_onehot + (1.0 - target_onehot) * alpha
    anneal = min(1.0, float(epoch) / max(1.0, float(anneal_epochs)))
    return nll + anneal * kl_dirichlet(alpha_tilde).mean()


def get_loaders(batch_size: int = 128, subset: int = 0, num_workers: int = 0):
    """CIFAR-10 train/test loaders with the paper's augmentation."""
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    train_set = torchvision.datasets.CIFAR10(
        root=os.path.join(REPO_ROOT, "data"), train=True, download=True,
        transform=train_tf,
    )
    test_set = torchvision.datasets.CIFAR10(
        root=os.path.join(REPO_ROOT, "data"), train=False, download=True,
        transform=test_tf,
    )
    if subset:
        train_set = Subset(train_set, range(min(subset, len(train_set))))
        test_set = Subset(test_set, range(min(subset, len(test_set))))
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, persistent_workers=num_workers > 0),
        DataLoader(test_set, batch_size=256, shuffle=False,
                   num_workers=num_workers, persistent_workers=num_workers > 0),
    )


@torch.no_grad()
def evaluate(model, loader, device):
    """Return ``(accuracy, mean total evidence or NaN)`` on ``loader``."""
    model.eval()
    correct = total = 0
    evidence_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out, alpha = model(x)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += y.numel()
        if alpha is not None:
            evidence_sum += alpha.sum(dim=1).sum().item()
    mean_S = evidence_sum / total if model.evidential else float("nan")
    return correct / total, mean_S


def checkpoint_path(arch: str, objective: str) -> str:
    """Default checkpoint path for an architecture/objective pair."""
    return os.path.join(REPO_ROOT, f"cifar10_{arch}_{objective}.pth")


def load_backbone(
    path: str, arch: str = "cnn64", evidential: bool = True, device: str = "cpu"
) -> Backbone:
    """Load a trained backbone checkpoint."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    model = Backbone(arch=arch, evidential=evidential)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval()


def main(argv=None):
    """Train the backbone and save the checkpoint plus the training curve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", choices=("edl", "ce"), default="edl")
    parser.add_argument("--arch", choices=("cnn64", "resnet18"), default="cnn64")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--anneal", type=int, default=10,
                        help="epochs over which the KL term is annealed in")
    parser.add_argument("--subset", type=int, default=0,
                        help="train/test on the first N samples (smoke tests)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers; measured slower than in-process "
                             "loading on this trunk (fork overhead), so 0 by default")
    parser.add_argument("--threads", type=int, default=8,
                        help="torch intra-op threads; raise it when workers == 0")
    parser.add_argument("--device", default="cpu",
                        help="cpu only by default: MPS aborts in _mps_linear here")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    out_path = args.out or checkpoint_path(args.arch, args.objective)
    history_path = os.path.join(
        REPO_ROOT, "experiments", f"history_{args.arch}_{args.objective}.json"
    )
    evidential = args.objective == "edl"
    print(f"[INFO] objective={args.objective} arch={args.arch} "
          f"device={args.device} epochs={args.epochs} -> {out_path}")

    train_loader, test_loader = get_loaders(
        args.batch_size, args.subset, args.num_workers
    )
    model = Backbone(arch=args.arch, evidential=evidential).to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    ce_loss = nn.CrossEntropyLoss()

    history = []
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        running = 0.0
        batches = 0
        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)
            out, alpha = model(x)
            if evidential:
                target = torch.zeros(y.size(0), 10, device=args.device)
                target.scatter_(1, y[:, None], 1.0)
                loss = edl_loss(alpha, target, epoch - 1, args.anneal)
            else:
                loss = ce_loss(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
            batches += 1
        scheduler.step()

        accuracy, mean_S = evaluate(model, test_loader, args.device)
        elapsed = time.time() - start
        s_field = f"{mean_S:.2f}" if np.isfinite(mean_S) else "n/a"
        print(
            f"epoch {epoch:02d}  loss={running / batches:.4f}  "
            f"test_acc={accuracy:.4f}  mean S={s_field}  {elapsed:.1f}s",
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "loss": running / batches,
            "test_acc": accuracy,
            "mean_S": mean_S,
            "seconds": elapsed,
        })

        if accuracy >= best_acc:
            best_acc = accuracy
            torch.save(
                {"model": model.state_dict(), "epoch": epoch,
                 "test_acc": accuracy, "arch": args.arch,
                 "objective": args.objective},
                out_path,
            )

    with open(history_path, "w", encoding="utf-8") as handle:
        json.dump({"best_acc": best_acc, "history": history}, handle, indent=2)
    print(f"[INFO] best test accuracy {best_acc:.4f}; checkpoint -> {out_path}")
    print(f"[INFO] history -> {history_path}")


if __name__ == "__main__":
    main()
