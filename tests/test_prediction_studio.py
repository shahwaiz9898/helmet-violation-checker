"""Tests that run without a trained checkpoint, the dataset or any download."""

from pathlib import Path
import sys

import pytest
import torch
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import inference  # noqa: E402
from train import check_no_leakage, original_name, read_voc_folder  # noqa: E402


def write_voc(folder: Path, stem: str, box_names: list[str]) -> None:
    """Write one tiny photo + Pascal VOC annotation, like the Roboflow export."""
    Image.new("RGB", (416, 416)).save(folder / f"{stem}.jpg")
    objects = "".join(
        f"<object><name>{name}</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>"
        for name in box_names
    )
    (folder / f"{stem}.xml").write_text(
        f"<annotation><filename>{stem}.jpg</filename><size><width>416</width><height>416</height></size>"
        f"{objects}</annotation>", encoding="utf-8")


# ---------------------------------------------------------------- inference
def test_valid_image_is_accepted():
    assert inference.validate_image(Image.new("RGB", (416, 416)))


def test_non_images_and_huge_images_are_rejected():
    assert not inference.validate_image(None)
    assert not inference.validate_image("not an image")
    assert not inference.validate_image(Image.new("RGB", (inference.MAX_IMAGE_SIDE + 1, 10)))


def test_preprocess_gives_resnet_input_shape_for_any_mode_and_size():
    """Greyscale, transparent and non-square photos all become the same [1, 3, 224, 224] RGB batch."""
    for mode, size in (("RGB", (416, 416)), ("L", (640, 480)), ("RGBA", (100, 300))):
        batch = inference.preprocess(Image.new(mode, size))
        assert batch.shape == (1, 3, 224, 224)
        assert batch.dtype == torch.float32


def test_preprocess_rejects_invalid_input():
    with pytest.raises(ValueError):
        inference.preprocess("not an image")


def test_model_outputs_one_score_per_class():
    model = inference.build_model(pretrained=False).eval()
    with torch.no_grad():
        scores = model(torch.zeros(2, 3, 224, 224))
    assert scores.shape == (2, 2)


def test_predict_returns_both_classes_sorted_and_summing_to_one():
    torch.manual_seed(0)
    top = inference.predict(Image.new("RGB", (416, 416), "white"), inference.build_model(pretrained=False))
    assert {p["class_name"] for p in top} == {"no_violation", "violation"}
    assert top[0]["confidence"] >= top[1]["confidence"]
    assert abs(sum(p["confidence"] for p in top) - 1) < 0.001


def test_checkpoint_round_trip_with_safe_loader(tmp_path):
    """A checkpoint saved like train.py saves it must load with weights_only=True (the safe loader)."""
    model = inference.build_model(pretrained=False)
    config = {"experiment": "test", "torch_version": str(torch.__version__), "splits": {"train": {"photos": 1}}}
    path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "config": config}, path)
    loaded_model, transform, loaded_config = inference.load_checkpoint(path)
    assert loaded_config == config
    assert len(inference.predict(Image.new("RGB", (416, 416)), loaded_model, transform)) == 2


def test_checkpoint_is_downloaded_when_missing(tmp_path):
    """The online app has no artifacts/ folder: ensure_checkpoint() must fetch the file from its URL."""
    source = tmp_path / "release_asset.pt"
    torch.save({"state_dict": inference.build_model(pretrained=False).state_dict(), "config": {}}, source)
    target = tmp_path / "artifacts" / "best_model.pt"
    assert inference.ensure_checkpoint(target, source.as_uri())  # file:// URL stands in for the GitHub Release
    assert target.exists() and target.stat().st_size == source.stat().st_size
    assert not inference.ensure_checkpoint(tmp_path / "other.pt", url="")  # no URL and no file -> False


def test_missing_checkpoint_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        inference.load_checkpoint(tmp_path / "missing.pt")


def test_sample_images_are_valid():
    samples = sorted((PROJECT_DIR / "sample_images").glob("*.jpg"))
    assert len(samples) == 6
    for path in samples:
        with Image.open(path) as image:
            assert inference.validate_image(image)


# ---------------------------------------------------------------- data preparation
def test_one_rider_without_helmet_makes_the_photo_a_violation(tmp_path):
    write_voc(tmp_path, "all_helmets", ["With Helmet", "With Helmet"])
    write_voc(tmp_path, "one_without", ["With Helmet", "Without Helmet", "With Helmet"])
    write_voc(tmp_path, "no_riders", [])
    records = {r["path"].stem: r for r in read_voc_folder(tmp_path)}
    assert records["all_helmets"]["label"] == 0
    assert records["one_without"]["label"] == 1
    assert (records["one_without"]["with_helmet"], records["one_without"]["without_helmet"]) == (2, 1)
    assert "no_riders" not in records  # photos without any rider box are skipped


def test_augmented_copies_share_one_original_name():
    a = Path("BikesHelmets100_png_jpg.rf.14401dde2d6c7e132e0e14c2da052a08.jpg")
    b = Path("BikesHelmets100_png_jpg.rf.1ac1fe36fbf3a4987e73c1d990a03225.jpg")
    assert original_name(a) == original_name(b) == "BikesHelmets100"


def test_leakage_check_stops_shared_photos():
    clean = {"train": [{"original": "A"}], "validation": [{"original": "B"}], "test": [{"original": "C"}]}
    check_no_leakage(clean)  # no error
    leaky = {"train": [{"original": "A"}], "validation": [{"original": "B"}], "test": [{"original": "A"}]}
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(leaky)


def test_gitignore_keeps_data_and_checkpoints_out():
    ignored = (PROJECT_DIR / ".gitignore").read_text(encoding="utf-8").split()
    for entry in ("data/", "artifacts/", "*.pt", "*.pth", ".venv/", "__pycache__/"):
        assert entry in ignored
