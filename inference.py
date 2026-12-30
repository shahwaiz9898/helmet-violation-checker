"""
Helmet Violation Checker - inference.py
=======================================
Reusable inference for the helmet transfer-learning model.

1. build_model()      -> the same ResNet18 shape used in training (2-class head)
2. load_checkpoint()  -> restore the best validation checkpoint + its config
3. preprocess()       -> the SAME evaluation transform used for validation and test
4. predict()          -> both classes with probabilities, most likely first

Command line (after `python train.py`):
  python inference.py sample_images/some_photo.jpg
"""

from pathlib import Path
import os
import sys
import urllib.request

import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "artifacts" / "best_model.pt"
# Checkpoints are not committed to Git. For the online app, the trained checkpoint is attached to a
# GitHub Release and downloaded on first use. Set HELMET_MODEL_URL to use a different location.
MODEL_URL = os.environ.get(
    "HELMET_MODEL_URL",
    "https://github.com/shahwaiz9898/helmet-violation-checker/releases/download/v1.0/best_model.pt",
)
# Label 0 = every rider in the photo wears a helmet; label 1 = at least one rider has no helmet.
CLASS_NAMES = ["no_violation", "violation"]
DISPLAY_NAMES = {"no_violation": "No violation", "violation": "Violation"}
IMAGE_SIZE = 224
MAX_IMAGE_SIDE = 4096
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(pretrained: bool = False) -> nn.Module:
    """ResNet18 with its 1,000-class ImageNet layer replaced by a 2-class layer.

    pretrained=True downloads the ImageNet weights (used for training).
    pretrained=False builds an empty shell (used before loading our own checkpoint).
    """
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def normalize():
    """Scale each colour channel with the ImageNet mean/std the pretrained ResNet18 was trained with."""
    weights_transform = ResNet18_Weights.DEFAULT.transforms()
    return transforms.Normalize(weights_transform.mean, weights_transform.std)


def evaluation_transform(image_size: int = IMAGE_SIZE):
    """Resize the WHOLE photo to image_size x image_size (no centre crop, so riders at the edges are kept),
    convert to a tensor and normalise. Used for validation, test and every app prediction."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize(),
    ])


def validate_image(image) -> bool:
    """True only for a real PIL image with a sensible size."""
    return (
        isinstance(image, Image.Image)
        and 0 < image.width <= MAX_IMAGE_SIDE
        and 0 < image.height <= MAX_IMAGE_SIDE
    )


def preprocess(image: Image.Image, transform=None) -> torch.Tensor:
    """Turn one image into a batch tensor of shape [1, 3, size, size] (size 224 by default)."""
    if not validate_image(image):
        raise ValueError(f"Please use a valid image no larger than {MAX_IMAGE_SIDE} x {MAX_IMAGE_SIDE} pixels.")
    transform = transform or evaluation_transform()
    # convert("RGB"): greyscale or transparent images become the 3 colour channels ResNet18 expects.
    return transform(image.convert("RGB")).unsqueeze(0)


def ensure_checkpoint(path: Path = CHECKPOINT_PATH, url: str = MODEL_URL) -> bool:
    """Download the checkpoint from `url` if it isn't on disk yet. Returns True if the file exists afterwards."""
    if path.exists() or not url:
        return path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)  # only rename once the whole file has arrived
    return True


def load_checkpoint(path: Path = CHECKPOINT_PATH):
    """Rebuild the model, load the saved weights, and return (model, transform, config)."""
    if path == CHECKPOINT_PATH:
        ensure_checkpoint(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Run `python train.py` first.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE).eval()
    # Use the same image size the selected model was trained and validated with.
    config = checkpoint["config"]
    return model, evaluation_transform(config.get("image_size", IMAGE_SIZE)), config


def predict(image: Image.Image, model: nn.Module, transform=None) -> list[dict]:
    """Return [{"class_name": ..., "confidence": 0..1}, ...] for both classes, most likely first."""
    batch = preprocess(image, transform).to(DEVICE)
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1)[0].tolist()
    ranked = sorted(zip(CLASS_NAMES, probabilities), key=lambda pair: -pair[1])
    return [{"class_name": name, "confidence": round(prob, 4)} for name, prob in ranked]


if __name__ == "__main__":
    model, transform, config = load_checkpoint()
    print(f"Loaded {config['experiment']} (epoch {config['best_epoch']}, "
          f"validation macro F1 {config['best_validation_macro_f1']:.3f})")
    paths = sys.argv[1:] or sorted(str(p) for p in (ROOT / "sample_images").iterdir() if p.suffix.lower() in {".jpg", ".png"})
    for image_path in paths:
        with Image.open(image_path) as image:
            top = predict(image, model, transform)
        print(f"{Path(image_path).name:28s} -> {DISPLAY_NAMES[top[0]['class_name']]:13s} {top[0]['confidence']:.1%}")
