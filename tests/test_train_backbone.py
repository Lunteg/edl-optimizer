"""Tests for the evidential backbone (``experiments/train_backbone.py``).

Only the parts that do not need CIFAR-10 are tested: the loss has to be a
proper Type-II MLE objective (non-negative KL term, lower for confident
correct evidence) and the checkpoint has to round-trip.
"""

import os
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from train_backbone import (  # noqa: E402
    Backbone,
    edl_loss,
    kl_dirichlet,
    load_backbone,
)


def test_kl_is_zero_for_the_uniform_prior():
    alpha = torch.ones(4, 10)
    assert torch.allclose(kl_dirichlet(alpha), torch.zeros(4), atol=1e-6)


def test_kl_is_non_negative():
    torch.manual_seed(0)
    alpha = 1.0 + torch.rand(16, 10) * 5.0
    assert torch.all(kl_dirichlet(alpha) >= -1e-6)


def test_edl_loss_prefers_confident_correct_evidence():
    target = torch.zeros(1, 10)
    target[0, 3] = 1.0
    good = torch.ones(1, 10)
    good[0, 3] = 50.0
    bad = torch.full((1, 10), 5.0)
    loss_good = edl_loss(good, target, epoch=100, anneal_epochs=10)
    loss_bad = edl_loss(bad, target, epoch=100, anneal_epochs=10)
    assert loss_good < loss_bad


def test_annealing_scales_the_kl_term():
    target = torch.zeros(1, 10)
    target[0, 0] = 1.0
    alpha = torch.full((1, 10), 3.0)
    early = edl_loss(alpha, target, epoch=0, anneal_epochs=10)
    late = edl_loss(alpha, target, epoch=10, anneal_epochs=10)
    assert early < late


def test_evidential_head_returns_alpha_above_one():
    model = Backbone(arch="cnn64", evidential=True).eval()
    with torch.no_grad():
        evidence, alpha = model(torch.zeros(2, 3, 32, 32))
    assert torch.all(evidence >= 0.0)
    assert torch.allclose(alpha, evidence + 1.0)
    assert alpha.shape == (2, 10)


def test_plain_head_returns_logits_only():
    model = Backbone(arch="cnn64", evidential=False).eval()
    with torch.no_grad():
        out, alpha = model(torch.zeros(2, 3, 32, 32))
    assert alpha is None
    assert out.shape == (2, 10)
    assert torch.any(out < 0.0)


def test_checkpoint_round_trip(tmp_path):
    model = Backbone(arch="cnn64", evidential=True)
    path = tmp_path / "ckpt.pth"
    torch.save({"model": model.state_dict(), "epoch": 1, "test_acc": 0.5}, path)
    loaded = load_backbone(str(path), arch="cnn64", evidential=True)
    with torch.no_grad():
        a = model.eval()(torch.zeros(1, 3, 32, 32))[1]
        b = loaded(torch.zeros(1, 3, 32, 32))[1]
    assert torch.allclose(a, b)


def test_unknown_arch_is_rejected():
    with pytest.raises(ValueError):
        Backbone(arch="vgg")
