"""Tests for the dataset builders used by the pilots (``experiments``).

Only the local, offline properties are checked: the Textures split of DTD must
arrive as ImageNet-normalised 32x32 tensors with integer labels, exactly as in
``experiments/run_real_logits.py``.  The test is skipped when ``data/dtd`` is
absent, so the suite still passes without the 600 MB download.
"""

import os
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from run_pilot import build_dataset, get_transforms  # noqa: E402

DTD_ROOT = os.path.join(REPO_ROOT, "data", "dtd")
needs_dtd = pytest.mark.skipif(
    not os.path.isdir(DTD_ROOT), reason="data/dtd not downloaded")


def test_transforms_are_32x32_and_normalised():
    """``resized`` maps any PIL image to a (3, 32, 32) float tensor, normalised.

    ``cifar`` deliberately does not resize (CIFAR images are already 32x32).
    """
    from PIL import Image

    cifar, resized = get_transforms()
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (37, 41, 3), dtype=np.uint8))
    tensor = resized(image)
    assert tensor.shape == (3, 32, 32)
    assert tensor.dtype == torch.float32
    # ImageNet normalisation: raw pixels in [0, 1] become values outside it.
    assert float(tensor.min()) < 0.0
    assert float(tensor.max()) > 1.0
    assert cifar(image).shape == (3, 37, 41)


def test_unknown_dataset_raises():
    """A misspelled name fails instead of silently returning CIFAR-10."""
    with pytest.raises(ValueError, match="unknown dataset"):
        build_dataset("Texturz")


@needs_dtd
def test_textures_split_shape_and_labels():
    """DTD test: 1 880 images, 32x32 normalised tensors, integer labels."""
    dataset = build_dataset("Textures")
    assert len(dataset) == 1880
    image, label = dataset[0]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert isinstance(label, int)
    # Normalisation must be applied: the ImageNet mean/std put most entries
    # inside [-3, 3], unlike raw ToTensor output which is confined to [0, 1].
    assert float(image.min()) < 0.0 or float(image.max()) > 1.0
