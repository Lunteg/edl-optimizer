"""
Pilot: post-hoc uncertainty scores from the exact active-set geometry
=====================================================================
Feasibility study for the applied article (training-free toolkit):

    * ``MSP``     -- maximum softmax probability (baseline)
    * ``Energy``  -- free-energy score (baseline)
    * ``Vacuity`` -- ``K / S*`` of the *exact* optimum (baseline, fixed solver)
    * ``p*``      -- cardinality of the active set of the exact optimum (new)

The pilot answers three questions:

    1. Is the exact solver fast enough for a full benchmark?  (target: < 100 ms)
    2. Does ``p*`` separate ID from OOD at least as well as the baselines?
    3. Is there a lambda at which ``vacuity`` is degraded and ``p*`` is not?

Logits are cached to ``data/logits_pilot.npz`` so the model is evaluated once.

Usage
-----
    python experiments/run_pilot.py --n-samples 1000
    python experiments/run_pilot.py --datasets ID SVHN CIFAR-100 --lams 0.01 0.1 1.0
"""

import argparse
import io
import json
import os
import shutil
import ssl
import sys
import time
import urllib.request

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from run_real_logits import extract_data, load_model  # noqa: E402
from src.metrics import (  # noqa: E402
    compute_auroc,
    compute_energy,
    compute_fpr_at_tpr,
    compute_msp,
)
from src.solver import algorithm_1_exact, compute_S_crit  # noqa: E402
from src.utils import set_global_seed  # noqa: E402

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
LAMS_DEFAULT = (0.01, 0.03, 0.1, 0.3, 1.0)
CACHE = os.path.join(REPO_ROOT, "data", "logits_pilot.npz")

# Fast mirrors for the OOD test splits (parquet, HF CDN) with the column
# names used by the corresponding HuggingFace datasets.
PARQUET_SOURCES = {
    "SVHN": (
        "https://huggingface.co/datasets/ufldl-stanford/svhn/resolve/main/"
        "cropped_digits/test-00000-of-00001.parquet",
        "svhn_test.parquet",
        "image",
        "label",
    ),
    "CIFAR-100": (
        "https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/"
        "cifar100/test-00000-of-00001.parquet",
        "cifar100_test.parquet",
        "img",
        "fine_label",
    ),
}


class ParquetImageDataset(torch.utils.data.Dataset):
    """Image dataset backed by a HuggingFace parquet file.

    ``ufldl-stanford/svhn`` and ``uoft-cs/cifar100`` ship the same test
    images as ``torchvision`` but as small parquet files (24-47 MB), while
    the upstream hosts (ufldl.stanford.edu, cs.toronto.edu) are slow or
    unreachable.  Items are ``(PIL image, label)``, so the usual
    ``torchvision`` transforms apply unchanged.
    """

    def __init__(
        self,
        path: str,
        transform=None,
        image_column: str = "img",
        label_column: str = "label",
    ):
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=[image_column, label_column])
        self._blobs = [
            row["bytes"] for row in table.column(image_column).to_pylist()
        ]
        self._labels = table.column(label_column).to_pylist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self._blobs)

    def __getitem__(self, index: int):
        image = Image.open(io.BytesIO(self._blobs[index])).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self._labels[index]


def _download(url: str, path: str) -> None:
    """Download ``url`` to ``path`` using the certifi CA bundle."""
    import certifi

    context = ssl.create_default_context(cafile=certifi.where())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with urllib.request.urlopen(url, context=context, timeout=180) as response:
        with open(path, "wb") as handle:
            shutil.copyfileobj(response, handle)


def get_transforms():
    """Return the (32x32, ImageNet-normalised) transforms used in the paper."""
    cifar = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    resized = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return cifar, resized


def build_dataset(name: str, root: str = "./data"):
    """Build one dataset without downloading the whole OOD suite.

    Parameters
    ----------
    name : str
        One of ``ID`` (CIFAR-10 test), ``SVHN``, ``CIFAR-100``, ``Textures``
        (the 1 880 test images of DTD, resized to 32x32 exactly as in
        ``experiments/run_real_logits.py``).
    root : str, optional
        Data root (default: ``./data``, relative to the repository root).

    Returns
    -------
    torch.utils.data.Dataset
        Dataset whose items are (image, label).
    """
    cifar_tf, resized_tf = get_transforms()
    if name == "ID":
        return torchvision.datasets.CIFAR10(
            root=root, train=False, download=True, transform=cifar_tf
        )
    if name == "SVHN" or name == "CIFAR-100":
        url, filename, image_column, label_column = PARQUET_SOURCES[name]
        path = os.path.join(REPO_ROOT, "data", filename)
        if not os.path.exists(path):
            print(f"[INFO] downloading {url}")
            _download(url, path)
        transform = resized_tf if name == "SVHN" else cifar_tf
        return ParquetImageDataset(
            path,
            transform=transform,
            image_column=image_column,
            label_column=label_column,
        )
    if name == "Textures":
        return torchvision.datasets.DTD(
            root=root, split="test", download=True, transform=resized_tf
        )
    raise ValueError(f"unknown dataset: {name}")


def load_or_extract(names, n_samples: int, device: str):
    """Return ``{name: (logits, eta)}``, using the on-disk cache when possible."""
    cache = {}
    if os.path.exists(CACHE):
        with np.load(CACHE) as npz:
            cache = {k: npz[k] for k in npz.files}

    missing = [n for n in names if f"{n}_eta" not in cache]
    if missing:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        model = load_model(10, device)
        for name in missing:
            print(f"[INFO] extracting {n_samples} logits for {name} ({device})...")
            loader = DataLoader(build_dataset(name), batch_size=128, shuffle=False)
            logits, eta = extract_data(model, loader, n_samples, device)
            cache[f"{name}_logits"] = logits
            cache[f"{name}_eta"] = eta
        np.savez_compressed(CACHE, **cache)
        print(f"[INFO] cached logits to {CACHE}")

    return {n: (cache[f"{n}_logits"], cache[f"{n}_eta"]) for n in names}


def exact_stats(eta: np.ndarray, lam: float, K: int):
    """Compute ``S*`` and ``p*`` for every row of ``eta``.

    Parameters
    ----------
    eta : np.ndarray
        Softmax probabilities of shape ``(N, K)``.
    lam : float
        Regularization parameter.
    K : int
        Number of classes.

    Returns
    -------
    S : np.ndarray
        Optimal total evidence per sample, shape ``(N,)``.
    p : np.ndarray
        Optimal active-set size per sample, shape ``(N,)``.
    """
    S = np.empty(len(eta))
    p = np.empty(len(eta), dtype=int)
    for i, row in enumerate(eta):
        S[i], p[i], _ = algorithm_1_exact(row, lam, K)
    return S, p


def main(argv=None):
    """Run the pilot and print the score table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--datasets", nargs="+", default=["ID", "SVHN"])
    parser.add_argument("--lams", nargs="+", type=float, default=list(LAMS_DEFAULT))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", default=os.path.join(REPO_ROOT, "experiments", "pilot_results.json")
    )
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    os.chdir(REPO_ROOT)          # load_model resolves the checkpoint relatively
    K = 10

    data = load_or_extract(args.datasets, args.n_samples, args.device)
    id_logits, id_eta = data["ID"]

    baselines = {
        # name -> (ID scores, higher_is_id); energy is a *lower*-is-ID score
        "MSP": (compute_msp(id_eta), True),
        "Energy": (compute_energy(id_logits), False),
    }

    print("\n" + "=" * 78)
    print(f"PILOT: exact active-set geometry as an uncertainty signal (N={len(id_eta)})")
    print("=" * 78)

    results = {"n_samples": int(len(id_eta)), "K": K, "baselines": {}, "lams": {}}

    for ood_name in args.datasets:
        if ood_name == "ID":
            continue
        ood_logits, ood_eta = data[ood_name]
        row = {}
        for name, (id_s, higher) in baselines.items():
            ood_s = compute_msp(ood_eta) if name == "MSP" else compute_energy(ood_logits)
            row[name] = compute_auroc(id_s, ood_s, higher_is_id=higher)
            row[f"{name}_fpr95"] = compute_fpr_at_tpr(id_s, ood_s, higher_is_id=higher)
        results["baselines"][ood_name] = row

    print(f"\n{'lambda':<8} {'OOD':<10} {'S_crit':<8} {'vac':<7} {'p*':<7} "
          f"{'FPR95 vac':<10} {'FPR95 p*':<9} {'mean p* ID/OOD':<15} {'t, s'}")
    print("-" * 78)

    for lam in args.lams:
        s_crit = compute_S_crit(lam, K)
        t0 = time.time()
        id_S, id_p = exact_stats(id_eta, lam, K)
        id_vac = K / id_S
        for ood_name in args.datasets:
            if ood_name == "ID":
                continue
            ood_logits, ood_eta = data[ood_name]
            ood_S, ood_p = exact_stats(ood_eta, lam, K)
            ood_vac = K / ood_S

            a_vac = compute_auroc(id_vac, ood_vac, higher_is_id=False)
            a_p = compute_auroc(id_p, ood_p, higher_is_id=False)
            f_vac = compute_fpr_at_tpr(id_vac, ood_vac, higher_is_id=False)
            f_p = compute_fpr_at_tpr(id_p, ood_p, higher_is_id=False)
            dt = time.time() - t0

            print(f"{lam:<8.3f} {ood_name:<10} {s_crit:<8.3f} {a_vac:<7.3f} "
                  f"{a_p:<7.3f} {f_vac:<10.3f} {f_p:<9.3f} "
                  f"{id_p.mean():.2f}/{ood_p.mean():.2f}      {dt:.1f}")

            results["lams"].setdefault(str(lam), {})[ood_name] = {
                "S_crit": float(s_crit),
                "auroc_vacuity": float(a_vac),
                "auroc_p": float(a_p),
                "fpr95_vacuity": float(f_vac),
                "fpr95_p": float(f_p),
                "mean_p_id": float(id_p.mean()),
                "mean_p_ood": float(ood_p.mean()),
                "mean_S_id": float(id_S.mean()),
                "mean_S_ood": float(ood_S.mean()),
                "frac_S_gt_scrit_id": float(np.mean(id_S > s_crit)),
                "frac_S_gt_scrit_ood": float(np.mean(ood_S > s_crit)),
            }

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
    print(f"\n[INFO] results written to {args.out}")

    print("\nBaselines (lambda-free):")
    for ood_name, row in results["baselines"].items():
        print(f"  {ood_name:<10} MSP={row['MSP']:.3f}  Energy={row['Energy']:.3f}"
              f"  (best={max(row['MSP'], row['Energy']):.3f})")


if __name__ == "__main__":
    main()
