"""
EDL Optimizer: Certified Face-Enumeration for Regularized Dirichlet Likelihood

This package implements the mathematical framework and Algorithm 1 from:
"Geometry of Regularized Dirichlet Likelihood: Structural Theorem,
 SOSC Characterization, and Certified Face-Enumeration Algorithm"
"""

from .core import (
    theta_exact,
    h_exact,
    compute_g_p,
    kl_dirichlet,
    compute_loss,
)
from .solver import algorithm_1_exact, compute_S_crit
from .metrics import compute_msp, compute_energy, compute_auroc
from .posthoc import (
    active_set_score,
    mean_vacuity,
    solve_geometry,
    target_lambda,
    vacuity_score,
)
from .baselines import (
    ash_transform,
    knn_distance,
    linear_logits,
    react_clip,
    relative_mahalanobis,
)

__version__ = "1.1.0"
__all__ = [
    "theta_exact",
    "h_exact",
    "compute_g_p",
    "kl_dirichlet",
    "compute_loss",
    "algorithm_1_exact",
    "compute_S_crit",
    "compute_msp",
    "compute_energy",
    "compute_auroc",
    "solve_geometry",
    "vacuity_score",
    "active_set_score",
    "mean_vacuity",
    "target_lambda",
    "knn_distance",
    "react_clip",
    "ash_transform",
    "linear_logits",
    "relative_mahalanobis",
]