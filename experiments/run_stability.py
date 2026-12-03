"""
How far can the softmax be perturbed before ``p*`` changes?
=========================================================
The diagnostic of Article 2 is ``mean p*``, the average size of the active set of
the exact solver on the ID pool.  An exact solver invites the objection that
``p*`` is a numerical artefact: a value obtained by enumerating faces of the
simplex could in principle flip under a rounding error.  The script answers it by
perturbing the softmax multiplicatively,

    eta_i -> eta_i * exp(sigma * z_i),   z_i ~ N(0, 1),   renormalised,

and reporting the share of objects whose ``p*`` changes at each ``sigma``.  The
perturbation is multiplicative because softmax outputs live on the simplex and
their sampling error is relative, not absolute.

Three quantities are tracked, because they are not equally well identified:

* ``p*`` -- the *count* of coordinates with ``alpha_i > 1``.  Its boundary is the
  degenerate vertex (``eta`` uniform, ``alpha = 1`` everywhere, ``p* = 0``,
  ``S* = K``); where the optimum sits next to it the count is a tie-break on a
  flat objective and flips under any perturbation while the objective hardly
  moves;
* ``S*`` -- the objective itself, reported as ``rel_ds``, the relative change of
  the mean ``S*``;
* ``u = K / S*`` -- the detector, reported as the change of its AUROC between the
  ID and the OOD pool.  This is the quantity the paper actually scores with.

The two pools are measured separately, because the diagnostic is defined on ID
objects (Table 2) while the detector also scores OOD objects, whose softmax is
close to uniform by construction.  A pool whose baseline has at least ``PLATEAU``
of objects with ``p* = 0`` is classified as a *plateau* one; its flip rate is
reported but only ``rel_ds`` and the drift of ``mean p*`` are gated.

One draw of the noise tensor is shared by all values of ``lambda`` of a backbone,
so the curves of one backbone differ by the regularisation and not by the
perturbation.

The cost is dominated by the backbones whose active sets are large
(``cnn64-ce-s43`` and ``resnet18-ce`` reach ``p* ≈ 5``), so the matrix can be
computed one backbone per process and combined afterwards:

    python experiments/run_stability.py --merge /tmp/stab_*.json

which only concatenates ``configs`` in ``--tags`` order and recomputes the
ceilings, i.e. the merged file is what a single sequential run would have
written.

Usage
-----
    python experiments/run_stability.py
    python experiments/run_stability.py --tags cnn64-edl --lams 0.1 --n 50
    python experiments/run_stability.py --merge /tmp/stab_*.json
    python experiments/run_stability.py --check
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.solver import algorithm_1_exact  # noqa: E402

TAGS = ("cnn64-ce-s42", "cnn64-ce-s43", "cnn64-edl", "resnet18-ce")
LAMS = (0.1, 0.01)
POOLS = ("ID", "SVHN")
SIGMAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
OUT = os.path.join(REPO_ROOT, "experiments", "stability_results.json")
MONOTONE_TOL = 0.02
MAX_FLIP_10 = 0.15
MAX_REL_DS = 0.02
MAX_DRIFT = 0.10
MAX_D_AUROC = 0.01
PLATEAU = 0.05


def solve(eta, lam, K):
    """``(S*, p*)`` of every row of ``eta``."""
    total = np.empty(len(eta))
    active = np.empty(len(eta), dtype=int)
    for index, row in enumerate(eta):
        total[index], active[index], _alpha = algorithm_1_exact(row, lam, K)
    return total, active


def perturb(eta, noise, sigma):
    """Multiplicative simplex perturbation of relative size ``sigma``."""
    moved = eta * np.exp(sigma * noise)
    return moved / moved.sum(axis=1, keepdims=True)


def u_auroc(id_total, ood_total, K):
    """AUROC of ``u = K / S*`` between the ID and the OOD pool."""
    label = np.concatenate([np.zeros(len(id_total)), np.ones(len(ood_total))])
    scores = np.concatenate([K / id_total, K / ood_total])
    return float(roc_auc_score(label, scores))


def baseline(eta, lams, K):
    """``(S*, p*)``, the histogram and the regime of a pool per ``lambda``."""
    out = {}
    for lam in lams:
        total, active = solve(eta, lam, K)
        frac_zero = float((active == 0).mean())
        out[lam] = {"total": total, "active": active,
                    "hist": np.bincount(active).tolist(),
                    "mean_p": float(active.mean()),
                    "mean_s": float(total.mean()),
                    "frac_zero": frac_zero,
                    "regime": ("plateau" if frac_zero >= PLATEAU
                               else "identified"),
                    "rows": []}
    return out


def run_backbone(tag, lams, args):
    """Stability matrix of one backbone over the pools and the ``lambda`` grid."""
    path = os.path.join(REPO_ROOT, "data", "tuf5t_%s.npz" % tag)
    with np.load(path) as npz:
        pools = {"ID": npz["ID_eta"][:args.n], "SVHN": npz["SVHN_eta"][:args.n]}
    K = int(pools["ID"].shape[1])
    base = {label: baseline(eta, lams, K) for label, eta in pools.items()}
    u_curve = {lam: {"base": u_auroc(base["ID"][lam]["total"],
                                     base["SVHN"][lam]["total"], K),
                     "rows": []} for lam in lams}
    for label in POOLS:
        for lam in lams:
            cell = base[label][lam]
            print("[%s %s lam=%.2f n=%d] %-10s mean p* %.3f, p*=0 in %.1f %%,"
                  " histogram %s" % (tag, label, lam, len(pools[label]),
                                      cell["regime"], cell["mean_p"],
                                      100.0 * cell["frac_zero"], cell["hist"]),
                  flush=True)
    rng = np.random.default_rng(args.seed)
    for sigma in args.sigmas:
        # One noise tensor per (pool, draw) is shared by every lambda, so the
        # difference between two curves of one backbone is not sampling noise.
        noise = {label: [rng.normal(size=eta.shape)
                         for _draw in range(args.draws)]
                 for label, eta in pools.items()}
        moved = {(label, lam): [solve(perturb(eta, draw, sigma), lam, K)
                                for draw in noise[label]]
                 for label, eta in pools.items() for lam in lams}
        for label in POOLS:
            for lam in lams:
                cell = base[label][lam]
                flips, shifts, rel, means = [], [], [], []
                for total, active in moved[(label, lam)]:
                    flips.append(float((active != cell["active"]).mean()))
                    shifts.append(float(np.abs(active - cell["active"]).mean()))
                    rel.append(float(np.abs(total - cell["total"]).mean()
                                     / cell["total"].mean()))
                    means.append(float(active.mean()))
                cell["rows"].append(
                    {"sigma": sigma, "flip_rate": float(np.mean(flips)),
                     "mean_abs_dp": float(np.mean(shifts)),
                     "rel_ds": float(np.mean(rel)),
                     "mean_p_pert": float(np.mean(means)),
                     "rel_dp": float(abs(np.mean(means) - cell["mean_p"])
                                     / cell["mean_p"])})
                print("  %-14s %-4s lam=%.2f sigma=%-5.2f flip %.3f  |dp*| "
                      "%.3f  rel dS* %.4f  mean p* %.3f"
                      % (tag, label, lam, sigma, np.mean(flips),
                         np.mean(shifts), np.mean(rel), np.mean(means)),
                      flush=True)
        for lam in lams:
            moved_auroc = [u_auroc(moved[("ID", lam)][draw][0],
                                   moved[("SVHN", lam)][draw][0], K)
                           for draw in range(args.draws)]
            mean_auroc = float(np.mean(moved_auroc))
            u_curve[lam]["rows"].append(
                {"sigma": sigma, "auroc": mean_auroc,
                 "d_auroc": mean_auroc - u_curve[lam]["base"]})
            print("  %-14s u    lam=%.2f sigma=%-5.2f AUROC(u) %.4f -> %.4f "
                  "(%+.4f)" % (tag, lam, sigma, u_curve[lam]["base"],
                               mean_auroc, mean_auroc - u_curve[lam]["base"]),
                  flush=True)
    return [{"tag": tag, "lam": lam, "auroc_u": u_curve[lam],
             "pools": {label: {key: value for key, value in
                               base[label][lam].items()
                               if key not in ("total", "active")}
                       for label in POOLS}}
            for lam in lams]



def ceiling(payload, key, regimes=("plateau", "identified"), pools=POOLS,
            limit=0.1):
    """Largest ``key`` over the selected regimes and pools."""
    values = [row[key] for config in payload["configs"]
              for label in pools for row in config["pools"][label]["rows"]
              if config["pools"][label]["regime"] in regimes
              and row["sigma"] <= limit + 1e-9]
    return max(values) if values else 0.0


def check(payload):
    """Problems that would invalidate the manuscript's wording of stability."""
    problems = []
    rel_id = ceiling(payload, "rel_ds", ("identified",), ("ID",))
    rel_ood = ceiling(payload, "rel_ds", ("identified",), ("SVHN",))
    drift = ceiling(payload, "rel_dp", ("identified",), ("ID",))
    flip = ceiling(payload, "flip_rate", ("identified",), ("ID", "SVHN"))
    d_auroc = max(abs(row["d_auroc"]) for config in payload["configs"]
                  for row in config["auroc_u"]["rows"]
                  if row["sigma"] <= 0.1 + 1e-9)
    if rel_id > MAX_REL_DS:
        problems.append("relative change of S* on the ID pool reaches %.4f, "
                        "above %.2f: the diagnostic moves"
                        % (rel_id, MAX_REL_DS))
    if rel_ood > MAX_REL_DS:
        problems.append("relative change of S* on SVHN reaches %.4f, above "
                        "%.2f" % (rel_ood, MAX_REL_DS))
    if drift > MAX_DRIFT:
        problems.append("mean p* on the ID pool moves by %.3f, above %.2f"
                        % (drift, MAX_DRIFT))
    if flip > MAX_FLIP_10:
        problems.append("flip rate %.3f of an identified pool exceeds %.2f: "
                        "the count is not stable where the diagnostic is used"
                        % (flip, MAX_FLIP_10))
    if d_auroc > MAX_D_AUROC:
        problems.append("AUROC of u moves by %.4f, above %.3f: the detector "
                        "itself is perturbed" % (d_auroc, MAX_D_AUROC))
    for config in payload["configs"]:
        for label in POOLS:
            rates = [row["flip_rate"]
                     for row in config["pools"][label]["rows"]]
            for left, right in zip(rates, rates[1:]):
                if right < left - MONOTONE_TOL:
                    problems.append("%s %s lam=%.2f: flip rate falls from "
                                    "%.3f to %.3f"
                                    % (config["tag"], label, config["lam"],
                                       left, right))
                    break
    for problem in problems:
        print("  " + problem)
    if problems:
        print("%d problem(s)" % len(problems))
        return 1
    plateau = list(dict.fromkeys(
        config["tag"] + " " + label for config in payload["configs"]
        for label in POOLS
        if config["pools"][label]["regime"] == "plateau"))
    print("check passed: %d configurations; on the identified ones flip <= "
          "%.3f, drift of mean p* <= %.3f at sigma <= 10 %%"
          % (len(payload["configs"]), flip, drift))
    print("  rel change of S*: ID <= %.4f, SVHN <= %.4f; AUROC(u) moves by "
          "<= %.4f" % (rel_id, rel_ood, d_auroc))
    if plateau:
        print("  count not identified on %s: flip reaches %.3f, but the "
              "detector still moves by <= %.4f"
              % (", ".join(plateau),
                 ceiling(payload, "flip_rate", ("plateau",)), d_auroc))
    return 0



def pick(cell, sigma, key="flip_rate"):
    """The row of one pool at one ``sigma``."""
    for row in cell["rows"]:
        if abs(row["sigma"] - sigma) < 1e-9:
            return row[key]
    return float("nan")


def table(payload):
    """Markdown block of the matrix, for the manuscript."""
    shown = (0.01, 0.05, 0.1)
    print("| конфигурация | режим | `mean p*` | `p* = 0` | "
          "ID: σ = 1 / 5 / 10 % | SVHN: σ = 1 / 5 / 10 % | "
          "дрейф `mean p*` @10 % | rel Δ`S*` @10 % | ΔAUROC(`u`) @10 % |")
    print("|" + "---|" * 9)
    for config in payload["configs"]:
        ident = config["pools"]["ID"]
        ood = config["pools"]["SVHN"]
        drift = pick(ident, 0.1, "rel_dp")
        rel_ds = pick(ident, 0.1, "rel_ds")
        print("| `%s` / λ = %.2f | %s | %.3f | %.0f %% | %s | %s | "
              "%s | %s | %+.4f |"
              % (config["tag"], config["lam"], ident["regime"],
                 ident["mean_p"], 100.0 * ident["frac_zero"],
                 " / ".join("%.1f %%" % (100.0 * pick(ident, sigma))
                            for sigma in shown),
                 " / ".join("%.1f %%" % (100.0 * pick(ood, sigma))
                            for sigma in shown),
                 ("×%.1f" % (1.0 + drift)) if drift > 1.0
                 else "%.1f %%" % (100.0 * drift),
                 "%.2f %%" % (100.0 * rel_ds),
                 pick(config["auroc_u"], 0.1, "d_auroc")))


def merge(paths):
    """Combine per-backbone artifacts into one, in ``TAGS`` order."""
    payloads = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            payloads.append((path, json.load(handle)))
    first = payloads[0][1]
    for path, payload in payloads[1:]:
        for key in ("lams", "n", "draws", "sigmas", "seed"):
            if payload[key] != first[key]:
                raise SystemExit("%s has a different %s; the parts must match"
                                 % (path, key))
    present = {config["tag"] for _path, payload in payloads
               for config in payload["configs"]}
    return {"tags": [tag for tag in TAGS if tag in present],
            "lams": first["lams"], "n": first["n"], "draws": first["draws"],
            "sigmas": first["sigmas"], "seed": first["seed"],
            "configs": [config for tag in TAGS for _path, payload in payloads
                        for config in payload["configs"]
                        if config["tag"] == tag],
            "seconds": round(sum(payload["seconds"]
                                 for _path, payload in payloads), 1)}


def main(argv=None):
    """Perturb, re-solve, report the flip rate per noise level."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", default=list(TAGS))
    parser.add_argument("--lams", nargs="+", type=float, default=list(LAMS))
    parser.add_argument("--n", type=int, default=200,
                        help="objects per pool: ID and SVHN")
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--sigmas", nargs="+", type=float, default=list(SIGMAS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--merge", nargs="+",
                        help="per-backbone artifacts to combine")
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        with open(args.out, encoding="utf-8") as handle:
            return check(json.load(handle))
    started = time.time()
    if args.merge:
        payload = merge(args.merge)
    else:
        configs = []
        for tag in args.tags:
            configs += run_backbone(tag, args.lams, args)
        payload = {"tags": args.tags, "lams": args.lams, "n": 2 * args.n,
                   "draws": args.draws, "sigmas": args.sigmas,
                   "seed": args.seed, "configs": configs,
                   "seconds": round(time.time() - started, 1)}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    table(payload)
    print("wrote %s (%d configurations, %.0f s)"
          % (os.path.relpath(args.out, REPO_ROOT), len(payload["configs"]),
             payload["seconds"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

