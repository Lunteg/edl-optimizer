"""
Pilot 4 (pre-registered): does tail occupancy predict where the evidential term pays?
=====================================================================================
Pilot 3 showed that the post-hoc evidential score ``u = K / S*`` beats
MSP/energy by 2-4 AUROC points on a weak CE trunk, ties on a strong
ResNet-18, and is a no-op on an evidential head.  This script tests the
*explanation* of that pattern as a prediction: the same exact solver returns
the active-set size ``p*``, whose ID mean measures how much tail a backbone
leaves for the geometry to re-order, and ``mean p*`` should order the gain.

Scores (all oriented "higher = OOD"):

* ``MSP``    -- ``1 - max_k eta_k``
* ``Energy`` -- ``-logsumexp(logits)``
* ``H``      -- entropy of ``eta``
* ``D``      -- Mahalanobis distance to the nearest class centroid in the
  penultimate features (shared shrinkage covariance fitted on train features)
* ``u``      -- ``K / S*`` of the exact post-hoc optimum
* ``p*``     -- active-set size of the same optimum

Feature-space baselines (``src/baselines.py``, ``--no-baselines`` to disable):
``KNN`` (distance to the 10-th nearest train feature), ``ReAct`` (activations
clipped at the 90-th percentile of the train activations), ``ASH`` (per-sample
prune 65 / shave 90) and ``RMD`` (relative Mahalanobis).  They need the head
weights, so the checkpoint is always loaded even when the feature cache is
complete, and the head/feature pairing is verified against the cached logits
before anything is scored.

Aggregations on rank-Gaussianised ID-referenced scores (equal weights, as in
the manuscript): ``D``, ``D+H``, ``D+u``, ``D+H+u``, the gated
``D+H+w_u u`` with ``w_u = clip((S_crit - S*)/(S_crit - K), 0, 1)``, and — when
baselines are on — ``B+H`` and ``B+H+u`` for every baseline ``B``, so the
question "does ``u`` add on top of the modern detectors?" is answered per
detector instead of only for a cherry-picked best one.

The pre-registered hypotheses H1-H4 and the decision rules are in
``docs/pilot_notes.md`` (Pilot 4), written before this script was run; the
measured results and the verdicts are in the same file ("Pilot 4 results").
Pilot 5 (H5-H7, the baseline comparison) is pre-registered and reported there
too; it is the same script with ``--baselines`` and ``--out
experiments/pilot5_results.json``.
Checkpoints may be ``train_backbone.py`` ``Backbone`` files or a raw
``torchvision`` ResNet-18 state dict (``cifar10_resnet18.pth`` is the latter).

``--save-scores FILE.npz`` dumps every per-sample score of every split and
``lam`` (``"<lam>__<split>__<name>"``, plus ``S``, ``p``, ``conf`` = max eta and
the class labels; ``"meta"`` holds a JSON string).  The JSON above is enough
for the aggregate tables, but the stratified tables of the manuscript (AUROC
and Spearman inside confidence bins) need the individual samples, and
re-solving is the expensive part of a rerun.  ``--save-feats`` additionally
stores the float32 trunk features (``train`` too), which is what the KDE
density check needs; it is meant for the 512-d ResNet-18, where the cost is
tens of MB rather than hundreds.

Usage
-----
    python experiments/run_tuf.py --arch cnn64 --objective ce \\
        --checkpoint cifar10_cnn64_ce.pth --tag cnn64-ce-s42
    python experiments/run_tuf.py --arch resnet18 --objective ce \\
        --checkpoint cifar10_resnet18.pth --tag resnet18-ce --pool 2000
    python experiments/run_tuf.py --arch resnet18 --objective ce \\
        --checkpoint cifar10_resnet18.pth --tag resnet18-ce \\
        --splits ID SVHN CIFAR-100 Textures --cache data/tuf5t_resnet18-ce.npz \\
        --save-scores experiments/paper2_scores_resnet18-ce.npz --save-feats
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torchvision
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from run_pilot import build_dataset, get_transforms  # noqa: E402
from src.baselines import (  # noqa: E402
    ash_transform,
    knn_distance,
    linear_logits,
    react_clip,
    relative_mahalanobis,
)
from src.metrics import compute_energy, compute_fpr_at_tpr  # noqa: E402
from src.solver import algorithm_1_exact, compute_S_crit  # noqa: E402
from src.utils import set_global_seed  # noqa: E402
from train_backbone import checkpoint_path, load_backbone  # noqa: E402



@torch.no_grad()
def extract(model, loader, n_rows: int, device: str) -> dict:
    """Extract ``(features, eta, logits, alpha, labels)`` for ``n_rows`` items.

    ``features`` are the penultimate activations (``model.trunk``), ``eta`` the
    softmax of the head output, and ``alpha`` the Dirichlet parameters of an
    evidential head (``None`` for a cross-entropy head).
    """
    feats, logits, alphas, labels = [], [], [], []
    seen = 0
    for x, y in loader:
        if seen >= n_rows:
            break
        x = x.to(device)
        out, alpha = model(x)
        feats.append(model.trunk(x).flatten(1).cpu().numpy())
        logits.append(out.cpu().numpy())
        if alpha is not None:
            alphas.append(alpha.cpu().numpy())
        labels.append(np.asarray(y))
        seen += x.size(0)

    feats = np.concatenate(feats)[:n_rows].astype(np.float64)
    logits = np.concatenate(logits)[:n_rows].astype(np.float64)
    labels = np.concatenate(labels)[:n_rows].astype(int)
    if alphas:
        alpha = np.concatenate(alphas)[:n_rows].astype(np.float64)
        eta = alpha / alpha.sum(axis=1, keepdims=True)
    else:
        alpha = None
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        eta = exp / exp.sum(axis=1, keepdims=True)
    return {
        "feats": feats, "eta": eta, "logits": logits,
        "alpha": alpha, "labels": labels,
    }


def extract_train(model, n_train: int, device: str) -> dict:
    """Features of ``n_train`` unaugmented CIFAR-10 train images."""
    cifar_tf, _ = get_transforms()
    train_set = torchvision.datasets.CIFAR10(
        root=os.path.join(REPO_ROOT, "data"), train=True, download=True,
        transform=cifar_tf,
    )
    loader = DataLoader(train_set, batch_size=256, shuffle=False)
    print(f"[INFO] extracting {n_train} train features for the Gaussian fit...")
    return extract(model, loader, n_train, device)


class TorchvisionBackbone(torch.nn.Module):
    """Plain torchvision ResNet-18 wrapped to look like ``Backbone``.

    The bundled ``cifar10_resnet18.pth`` predates ``train_backbone.Backbone``:
    it is a raw ``torchvision`` state dict, so ``trunk`` is a prefix of the
    network and ``forward`` returns ``(logits, None)`` like a CE ``Backbone``.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.trunk = torch.nn.Sequential(*list(net.children())[:-1])

    def forward(self, x):
        """Return ``(logits, None)``."""
        return self.net(x), None


def load_model_any(path: str, arch: str, objective: str, device: str):
    """Load a ``Backbone`` checkpoint or a raw torchvision ResNet-18."""
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if "fc.weight" in state:
        net = torchvision.models.resnet18(
            weights=None, num_classes=state["fc.weight"].shape[0])
        net.conv1 = torch.nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = torch.nn.Identity()
        net.load_state_dict(state)
        print(f"[INFO] {os.path.basename(path)}: raw torchvision ResNet-18")
        return TorchvisionBackbone(net).to(device).eval()
    return load_backbone(
        path, arch=arch, evidential=(objective == "edl"), device=device)


def head_params(model) -> tuple:
    """Return ``(weight, bias, evidential)`` of a loaded backbone's head.

    Handles both checkpoint flavours: ``train_backbone.Backbone`` (``.head``)
    and the raw torchvision wrapper above (``.net.fc``).  The features in the
    cache are the flattened trunk output, i.e. exactly the head's input.
    """
    if hasattr(model, "net") and hasattr(model.net, "fc"):
        head, evidential = model.net.fc, False
    else:
        head = model.head
        evidential = bool(getattr(model, "evidential", False))
    weight = head.weight.detach().cpu().numpy().astype(np.float64)
    bias = head.bias.detach().cpu().numpy().astype(np.float64)
    return weight, bias, evidential


def verify_pairing(splits: dict, head: tuple, atol: float = 1e-3) -> float:
    """Check that the cached features and the head reproduce the cached logits.

    ``ReAct`` and ``ASH`` re-apply the head to transformed features, so a silent
    mismatch between the checkpoint and the cache (wrong architecture, wrong
    objective, stale ``npz``) would corrupt those baselines without raising
    anything.  The recomputation is done in float64 against the float32 cache,
    hence the loose default tolerance.

    Parameters
    ----------
    splits : dict
        ``{split: {"feats": ..., "logits": ...}}`` as returned by
        :func:`prepare_cache`.
    head : tuple
        ``(weight, bias, evidential)`` from :func:`head_params`.
    atol : float, optional
        Absolute tolerance on the logits (default: 1e-3).

    Returns
    -------
    float
        Worst absolute logit discrepancy across splits.

    Raises
    ------
    RuntimeError
        If the discrepancy exceeds ``atol``.
    """
    weight, bias, evidential = head
    worst = 0.0
    for entry in splits.values():
        expect = linear_logits(entry["feats"], weight, bias, evidential)
        worst = max(worst, float(np.abs(expect - entry["logits"]).max()))
    if worst > atol:
        raise RuntimeError(
            f"head/feature pairing check failed: max|delta logits| = {worst:.3e}"
            f" > {atol:.1e}; the checkpoint does not match the cached features")
    print(f"[INFO] head/feature pairing verified (max|delta logits| = {worst:.2e})")
    return worst


def baseline_scores(feats: np.ndarray, train: dict, head: tuple,
                    args) -> dict:
    """Feature-space baseline scores of one split (higher = OOD)."""
    weight, bias, evidential = head
    energy = lambda f: compute_energy(linear_logits(  # noqa: E731
        f, weight, bias, evidential))
    return {
        "KNN": knn_distance(train["feats"], feats, k=args.knn_k),
        "ReAct": energy(react_clip(feats, train["feats"], args.react_pct)),
        "ASH": energy(ash_transform(feats, args.ash_prune_pct,
                                    args.ash_shave_pct)),
        "RMD": relative_mahalanobis(feats, train["feats"], train["labels"],
                                    args.shrink),
    }


def prepare_cache(args, checkpoint: str, cache_path: str) -> tuple:
    """Return ``(splits, train, model)``, extracting and caching features.

    The model is loaded even when the cache is complete: the feature-space
    baselines need the head weights, and the pairing is verified every run.
    """
    fields = ["train_feats", "train_labels"] + [
        f"{split}_{key}" for split in args.splits
        for key in ("feats", "eta", "logits", "labels")
    ]
    cache = {}
    if os.path.exists(cache_path):
        with np.load(cache_path) as npz:
            cache = {key: npz[key] for key in npz.files}
    model = load_model_any(checkpoint, args.arch, args.objective, args.device)
    if all(field in cache for field in fields):
        print(f"[INFO] reusing feature cache {cache_path}")
    else:
        train = extract_train(model, args.n_train, args.device)
        cache["train_feats"] = train["feats"]
        cache["train_labels"] = train["labels"]
        for split in args.splits:
            print(f"[INFO] extracting {args.pool} rows for {split}...")
            loader = DataLoader(build_dataset(split), batch_size=256,
                                shuffle=False)
            row = extract(model, loader, args.pool, args.device)
            for key in ("feats", "eta", "logits", "labels"):
                cache[f"{split}_{key}"] = row[key]
            if row["alpha"] is not None:
                cache[f"{split}_alpha"] = row["alpha"]
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez_compressed(cache_path, **cache)
        print(f"[INFO] cached to {cache_path}")

    splits = {
        split: {key: cache.get(f"{split}_{key}")
                for key in ("feats", "eta", "logits", "labels", "alpha")}
        for split in args.splits
    }
    return splits, {"feats": cache["train_feats"],
                    "labels": cache["train_labels"]}, model


def fit_gaussians(feats: np.ndarray, labels: np.ndarray, K: int,
                  shrink: float = 0.01) -> tuple:
    """Class centroids and a Cholesky factor of the shrinkage precision.

    The shared covariance is ``(1 - shrink) * Sigma + shrink * tr(Sigma)/d * I``
    (the paper's shrinkage estimator, ``shrink = 0.01``); ``chol`` is lower
    triangular with ``Q = chol chol^T``, so ``d^2 = ||chol^{-1} (f - mu)||^2``.
    """
    d = feats.shape[1]
    means = np.zeros((K, d))
    scatter = np.zeros((d, d))
    for k in range(K):
        rows = feats[labels == k]
        means[k] = rows.mean(axis=0)
        centered = rows - means[k]
        scatter += centered.T @ centered
    cov = scatter / max(len(feats) - K, 1)
    cov = (1.0 - shrink) * cov + shrink * np.trace(cov) / d * np.eye(d)
    return means, np.linalg.cholesky(cov)


def mahalanobis(feats: np.ndarray, means: np.ndarray,
                chol: np.ndarray) -> np.ndarray:
    """Distance to the nearest class centroid under the shared covariance."""
    best = np.full(len(feats), np.inf)
    for mu in means:
        solved = np.linalg.solve(chol, (feats - mu).T)
        best = np.minimum(best, (solved * solved).sum(axis=0))
    return np.sqrt(best)


def entropy(eta: np.ndarray) -> np.ndarray:
    """Shannon entropy of every row of ``eta`` (nats)."""
    clipped = np.clip(eta, 1e-12, 1.0)
    return -(eta * np.log(clipped)).sum(axis=1)


def _solve_chunk(job) -> tuple:
    """Solve the exact geometry for one block of softmax rows."""
    eta, lam, K = job
    S = np.empty(len(eta))
    p = np.empty(len(eta), dtype=int)
    for i, row in enumerate(eta):
        S[i], p[i], _ = algorithm_1_exact(row, lam, K)
    return S, p


def solve_batch(eta: np.ndarray, lam: float, K: int, jobs: int = 1) -> tuple:
    """Return ``(S*, p*)`` for every row, optionally over several processes."""
    if jobs <= 1 or len(eta) < 200:
        return _solve_chunk((eta, lam, K))
    blocks = [block for block in np.array_split(eta, 2 * jobs) if len(block)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        out = list(pool.map(_solve_chunk, [(b, lam, K) for b in blocks]))
    return (
        np.concatenate([o[0] for o in out]),
        np.concatenate([o[1] for o in out]),
    )


SINGLES = ("MSP", "Energy", "H", "D", "u", "p*")
BASELINES = ("KNN", "ReAct", "ASH", "RMD")
FUSIONS = ("D", "D+H", "D+u", "D+H+u", "gated")


def rank_gauss(ref: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Map scores to z-values of their mid-rank within ``ref``.

    The transform is inductive: ``ref`` is always the ID pool, so no OOD data
    and no labels enter it.
    """
    ref = np.sort(np.asarray(ref, dtype=float))
    lo = np.searchsorted(ref, scores, side="left")
    hi = np.searchsorted(ref, scores, side="right")
    ranks = (lo + hi) / 2.0
    probs = (ranks + 1.0) / (len(ref) + 1.0)
    return norm.ppf(np.clip(probs, 1e-6, 1.0 - 1e-6))


def auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """AUROC with "higher score = more OOD"."""
    label = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    return float(roc_auc_score(label, np.concatenate([id_scores, ood_scores])))


def seed_means(id_z: dict, ood_z: dict, n: int, seeds) -> dict:
    """AUROC of every score over independent ``n``/``n`` draws from the pools."""
    draws = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        draws.append((
            rng.choice(len(next(iter(id_z.values()))), n, replace=False),
            rng.choice(len(next(iter(ood_z.values()))), n, replace=False),
        ))
    out = {}
    for name, values in id_z.items():
        per_seed = [auroc(values[ii], ood_z[name][io]) for ii, io in draws]
        out[name] = {
            "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed)),
            "per_seed": [float(v) for v in per_seed],
        }
    return out


def bootstrap_delta(id_z: dict, ood_z: dict, name_a: str, name_b: str,
                    n_boot: int, seed: int) -> dict:
    """Paired bootstrap CI of ``AUROC(a) - AUROC(b)`` on the pooled samples."""
    rng = np.random.default_rng(seed)
    n_id = len(id_z[name_a])
    n_ood = len(ood_z[name_a])
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        ii = rng.integers(0, n_id, n_id)
        io = rng.integers(0, n_ood, n_ood)
        deltas[i] = (
            auroc(id_z[name_a][ii], ood_z[name_a][io])
            - auroc(id_z[name_b][ii], ood_z[name_b][io])
        )
    return {
        "mean": float(deltas.mean()),
        "lo": float(np.percentile(deltas, 2.5)),
        "hi": float(np.percentile(deltas, 97.5)),
        "p_positive": float((deltas > 0).mean()),
    }


def raw_scores(entry: dict, S: np.ndarray, p: np.ndarray, K: int) -> dict:
    """All single scores of one split, oriented "higher = OOD"."""
    eta = entry["eta"]
    out = {
        "MSP": 1.0 - eta.max(axis=1),
        "Energy": compute_energy(entry["logits"]),
        "H": entropy(eta),
        "D": entry["D"],
        "u": K / S,
        "p*": p.astype(float),
    }
    for name, values in (entry.get("baselines") or {}).items():
        out[name] = values
    if entry.get("alpha") is not None:
        out["vacuity(model)"] = K / entry["alpha"].sum(axis=1)
        out["p*(model)"] = (entry["alpha"] > 1.0).sum(axis=1).astype(float)
    return out


def fuse(z: dict, w_u: np.ndarray) -> dict:
    """Equal-weight rank-Gaussian sums plus the gated variant."""
    out = {
        "D": z["D"],
        "D+H": z["D"] + z["H"],
        "D+u": z["D"] + z["u"],
        "D+H+u": z["D"] + z["H"] + z["u"],
        "gated": z["D"] + z["H"] + w_u * z["u"],
    }
    for name in BASELINES:
        if name in z:
            out[f"{name}+H"] = z[name] + z["H"]
            out[f"{name}+H+u"] = z[name] + z["H"] + z["u"]
    return out


SPLITS_DEFAULT = ("ID", "SVHN", "CIFAR-100")
K_DEFAULT = 10


def save_scores(path: str, dump: dict, meta: dict) -> None:
    """Write the per-sample arrays plus a ``meta`` JSON string to ``path``.

    The arrays are those accumulated by ``main`` (``"<lam>__<split>__<name>"``
    for every score, plus ``S``/``p``/``conf``/``labels`` and, with
    ``--save-feats``, the float32 features).  ``report_paper2.py`` is the only
    consumer; keeping ``meta`` inside the file means a stray copy of the npz
    still says which checkpoint, pool size and solver settings produced it.
    """
    payload = dict(dump)
    payload["meta"] = np.array(json.dumps(meta, sort_keys=True))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, **payload)
    numbers = sum(value.nbytes for value in dump.values())
    print(f"[INFO] per-sample scores written to {path} "
          f"({len(dump)} arrays, {numbers / 1e6:.1f} MB before compression)")


def main(argv=None):
    """Run one backbone through the pre-registered Pilot 4 protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cnn64", "resnet18"), default="cnn64")
    parser.add_argument("--objective", choices=("edl", "ce"), default="ce")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS_DEFAULT))
    parser.add_argument("--pool", type=int, default=2000,
                        help="rows per split (rank reference and bootstrap pool)")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--lams", nargs="+", type=float, default=[0.1])
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--shrink", type=float, default=0.01)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baselines", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="add KNN/ReAct/ASH/RMD and their fusions")
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--react-pct", type=float, default=90.0)
    parser.add_argument("--ash-prune-pct", type=float, default=65.0)
    parser.add_argument("--ash-shave-pct", type=float, default=90.0)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--save-scores", default=None,
                        help="npz with every per-sample score (see module doc)")
    parser.add_argument("--save-feats", action="store_true",
                        help="with --save-scores: also store float32 features")
    parser.add_argument("--out", default=os.path.join(
        REPO_ROOT, "experiments", "tuf_results.json"))
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    os.chdir(REPO_ROOT)
    K = K_DEFAULT
    tag = args.tag or f"{args.arch}-{args.objective}"
    checkpoint = args.checkpoint or checkpoint_path(args.arch, args.objective)
    cache_path = args.cache or os.path.join(REPO_ROOT, "data", f"tuf_{tag}.npz")

    splits, train, model = prepare_cache(args, checkpoint, cache_path)
    head = head_params(model)
    if args.baselines:
        verify_pairing(splits, head)
    means, chol = fit_gaussians(
        train["feats"], train["labels"], K, args.shrink)
    for entry in splits.values():
        entry["D"] = mahalanobis(entry["feats"], means, chol)
        if args.baselines:
            entry["baselines"] = baseline_scores(entry["feats"], train, head,
                                                 args)

    acc = float(
        (splits["ID"]["eta"].argmax(axis=1) == splits["ID"]["labels"]).mean())
    mode = "PILOT 4 + baselines (Pilot 5)" if args.baselines else "PILOT 4"
    print(f"\n{'=' * 90}\n{mode}: {tag}  (acc={acc:.4f}, pool={args.pool}, "
          f"draws of {args.n_samples})\n{'=' * 90}")

    seeds = [args.seed + i for i in range(args.seeds)]
    pool_rows = {split: int(len(entry["eta"]))
                 for split, entry in splits.items()}
    results = {"arch": args.arch, "objective": args.objective,
               "checkpoint": os.path.basename(checkpoint), "acc": acc,
               "pool": args.pool, "pool_rows": pool_rows,
               "n_samples": args.n_samples,
               "n_train": args.n_train, "shrink": args.shrink,
               "baselines": {"enabled": args.baselines, "knn_k": args.knn_k,
                             "react_pct": args.react_pct,
                             "ash_prune_pct": args.ash_prune_pct,
                             "ash_shave_pct": args.ash_shave_pct},
               "lams": {}}

    dump = {}
    for lam in args.lams:
        S_crit = compute_S_crit(lam, K)
        raw, weights = {}, {}
        for split, entry in splits.items():
            S, p = solve_batch(entry["eta"], lam, K, args.jobs)
            raw[split] = raw_scores(entry, S, p, K)
            weights[split] = np.clip((S_crit - S) / (S_crit - K), 0.0, 1.0)
            entry["S"], entry["p"] = S, p
            if args.save_scores:
                prefix = f"{lam}__{split}__"
                for name, values in raw[split].items():
                    dump[prefix + name] = np.asarray(values, dtype=np.float64)
                dump[prefix + "S"] = S
                dump[prefix + "p"] = p.astype(np.int32)
                dump[prefix + "conf"] = entry["eta"].max(axis=1)
                dump[prefix + "labels"] = entry["labels"].astype(np.int32)

        names = list(SINGLES) + [b for b in BASELINES if b in raw["ID"]]
        if "vacuity(model)" in raw["ID"]:
            names += ["vacuity(model)", "p*(model)"]
        z = {
            split: {name: rank_gauss(raw["ID"][name], raw[split][name])
                    for name in names if name in raw[split]}
            for split in splits
        }
        z = {split: {**z[split], **fuse(z[split], weights[split])}
             for split in splits}

        diag = {
            "mean_p_star": float(raw["ID"]["p*"].mean()),
            "mean_S_id": float(splits["ID"]["S"].mean()),
            "S_crit": float(S_crit),
            "headroom": float(1.0 - splits["ID"]["S"].mean() / S_crit),
            "spearman_H_u": float(spearmanr(raw["ID"]["H"],
                                            raw["ID"]["u"]).statistic),
            "spearman_energy_msp": float(spearmanr(
                raw["ID"]["Energy"], raw["ID"]["MSP"]).statistic),
        }
        if "vacuity(model)" in raw["ID"]:
            diag["frac_alpha_gt1"] = float(
                (splits["ID"]["alpha"] > 1.0).mean())
            diag["spearman_u_model"] = float(spearmanr(
                raw["ID"]["u"], raw["ID"]["vacuity(model)"]).statistic)
        results["lams"][str(lam)] = {"diag": diag, "splits": {}}

        print(f"\nlam={lam}  mean p*(ID)={diag['mean_p_star']:.2f}  "
              f"mean S*(ID)={diag['mean_S_id']:.2f}  S_crit={S_crit:.2f}  "
              f"headroom={diag['headroom']:.3f}")
        od = [split for split in args.splits if split != "ID"]
        fusions = [key for key in z[od[0]] if key not in set(names)]
        print(f"{'score':<12}" + "".join(f"{split:<26}" for split in od))
        print("-" * 90)

        per_split = {}
        for split in od:
            metrics = seed_means(z["ID"], z[split], args.n_samples, seeds)
            classical = ["MSP", "Energy", "H", "D"]
            present = [name for name in BASELINES if name in metrics]
            best = max(classical, key=lambda s: metrics[s]["mean"])
            best_all = max(classical + present,
                           key=lambda s: metrics[s]["mean"])
            pairs = [("u", "H"), ("u", "MSP"), ("D+H+u", best),
                     ("gated", best), ("D+H+u", "D+H"), ("D+H+u", "D")]
            for name in present:
                pairs += [(f"{name}+H+u", f"{name}+H"), ("D+H+u", name),
                          ("u", name), (name, "H"), (name, best)]
            if present:
                pairs += [("D+H+u", best_all), ("gated", best_all)]
            deltas = {}
            for a, b in pairs:
                deltas[f"{a} - {b}"] = bootstrap_delta(
                    z["ID"], z[split], a, b, args.boot, args.seed)
            per_split[split] = {
                "auroc": {k: v["mean"] for k, v in metrics.items()},
                "auroc_std": {k: v["std"] for k, v in metrics.items()},
                "best_single": best,
                "best_single_all": best_all,
                "delta": deltas,
                "fpr95": {k: float(compute_fpr_at_tpr(
                    z["ID"][k], z[split][k], higher_is_id=False))
                    for k in ("MSP", "Energy", "H", "D", "u", "p*",
                              *present, *fusions)},
            }
        results["lams"][str(lam)]["splits"] = per_split

        printed = [name for name in names + fusions
                   if name in per_split[od[0]]["auroc"]]
        for name in printed:
            cells = [f"{per_split[s]['auroc'][name]:.3f}"
                     f"±{per_split[s]['auroc_std'][name]:.3f}" for s in od]
            print(f"{name:<12}" + "".join(f"{c:<26}" for c in cells))

        for split in od:
            cell = per_split[split]
            print(f"  {split}: best fixed single = {cell['best_single']}"
                  f" (all scores: {cell['best_single_all']})")
            for key, val in cell["delta"].items():
                print(f"    d[{key:<18}] = {val['mean']:+.4f} "
                      f"[{val['lo']:+.4f}; {val['hi']:+.4f}]")

    if args.save_scores:
        meta = {"tag": tag, "arch": args.arch, "objective": args.objective,
                "checkpoint": os.path.basename(checkpoint), "acc": acc,
                "pool": args.pool, "pool_rows": pool_rows,
                "splits": list(args.splits), "lams": list(args.lams),
                "seed": args.seed, "n_samples": args.n_samples,
                "n_train": args.n_train, "shrink": args.shrink,
                "knn_k": args.knn_k, "react_pct": args.react_pct,
                "ash_prune_pct": args.ash_prune_pct,
                "ash_shave_pct": args.ash_shave_pct,
                "feats": bool(args.save_feats)}
        if args.save_feats:
            for split, entry in splits.items():
                dump[f"{split}__feats"] = entry["feats"].astype(np.float32)
            dump["train__feats"] = train["feats"].astype(np.float32)
            dump["train__labels"] = train["labels"].astype(np.int32)
        save_scores(args.save_scores, dump, meta)

    merged = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as handle:
            merged = json.load(handle)
    merged[tag] = results
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(merged, handle, indent=2, sort_keys=True)
    print(f"\n[INFO] results written to {args.out} (key '{tag}')")


if __name__ == "__main__":
    main()
