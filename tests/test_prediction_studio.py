"""Tests that run without a trained checkpoint or any download."""

from pathlib import Path
import sys

import pytest
import torch
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import inference  # noqa: E402
from train import make_splits  # noqa: E402


def test_valid_image_is_accepted():
    assert inference.validate_image(Image.new("RGB", (32, 32)))


def test_non_images_and_huge_images_are_rejected():
    assert not inference.validate_image(None)
    assert not inference.validate_image("not an image")
    assert not inference.validate_image(Image.new("RGB", (2049, 10)))


def test_preprocess_gives_resnet_input_shape_for_any_mode():
    """Greyscale and transparent images are converted to the same [1, 3, 224, 224] RGB batch."""
    for mode in ("RGB", "L", "RGBA"):
        batch = inference.preprocess(Image.new(mode, (32, 32)))
        assert batch.shape == (1, 3, 224, 224)
        assert batch.dtype == torch.float32


def test_preprocess_rejects_invalid_input():
    with pytest.raises(ValueError):
        inference.preprocess("not an image")


def test_model_outputs_one_score_per_class():
    model = inference.build_model(pretrained=False).eval()
    with torch.no_grad():
        scores = model(torch.zeros(2, 3, 224, 224))
    assert scores.shape == (2, len(inference.CLASS_NAMES))


def test_predict_returns_sorted_probabilities():
    torch.manual_seed(0)
    model = inference.build_model(pretrained=False)
    top = inference.predict(Image.new("RGB", (32, 32), "white"), model, top_k=3)
    assert [p["class_name"] in inference.CLASS_NAMES for p in top] == [True, True, True]
    confidences = [p["confidence"] for p in top]
    assert confidences == sorted(confidences, reverse=True)
    assert 0 <= sum(confidences) <= 1.0001


def test_checkpoint_round_trip_with_safe_loader(tmp_path):
    """A checkpoint saved like train.py saves it must load with weights_only=True (the safe loader)."""
    model = inference.build_model(pretrained=False)
    config = {"experiment": "test", "torch_version": str(torch.__version__), "split_sizes": {"train": 1}}
    path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "config": config}, path)
    loaded_model, transform, loaded_config = inference.load_checkpoint(path)
    assert loaded_config == config
    top = inference.predict(Image.new("RGB", (32, 32)), loaded_model, transform)
    assert len(top) == 3


def test_missing_checkpoint_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        inference.load_checkpoint(tmp_path / "missing.pt")


def test_sample_images_are_valid():
    samples = sorted((PROJECT_DIR / "sample_images").glob("*.png"))
    assert len(samples) == 5
    for path in samples:
        with Image.open(path) as image:
            assert inference.validate_image(image)


def test_splits_are_balanced_and_never_overlap():
    """Train and validation come from the training pool without overlap; the test set is a separate pool."""
    train_labels = [c for c in range(10) for _ in range(120)]
    test_labels = [c for c in range(10) for _ in range(30)]
    train_idx, val_idx, test_idx = make_splits(train_labels, test_labels, per_class=30)
    assert (len(train_idx), len(val_idx), len(test_idx)) == (900, 300, 300)
    assert not set(train_idx) & set(val_idx)
    for class_id in range(10):
        assert sum(train_labels[i] == class_id for i in val_idx) == 30
        assert sum(test_labels[i] == class_id for i in test_idx) == 30


def test_splits_are_reproducible():
    labels = [c for c in range(10) for _ in range(120)]
    test_labels = [c for c in range(10) for _ in range(30)]
    assert make_splits(labels, test_labels, 30) == make_splits(labels, test_labels, 30)


def test_gitignore_keeps_data_and_checkpoints_out():
    ignored = (PROJECT_DIR / ".gitignore").read_text(encoding="utf-8").split()
    for entry in ("data/", "artifacts/", "*.pt", "*.pth", ".venv/", "__pycache__/"):
        assert entry in ignored
