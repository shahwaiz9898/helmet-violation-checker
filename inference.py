"""
Prediction Studio - inference.py
================================
Reusable inference for the CIFAR-10 transfer-learning model.

1. build_model()      -> the same ResNet18 shape used in training (10-class head)
2. load_checkpoint()  -> restore the best validation checkpoint + its config
3. preprocess()       -> the SAME evaluation transform used for validation and test
4. predict()          -> top-k classes with probabilities for one image

Command line (after `python train.py`):
  python inference.py sample_images/cat.png
"""

from pathlib import Path
import sys

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "artifacts" / "best_model.pt"
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
MAX_IMAGE_SIDE = 2048
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(pretrained: bool = False) -> nn.Module:
    """ResNet18 with its 1,000-class ImageNet layer replaced by a 10-class CIFAR-10 layer.

    pretrained=True downloads the ImageNet weights (used for training).
    pretrained=False builds an empty shell (used before loading our own checkpoint).
    """
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def evaluation_transform():
    """Resize to 256, centre-crop 224, convert to a tensor, normalise with ImageNet mean/std.

    This is the official preprocessing paired with the pretrained ResNet18 weights.
    Training uses it for validation/test, and inference uses it for every prediction.
    """
    return ResNet18_Weights.DEFAULT.transforms()


def validate_image(image) -> bool:
    """True only for a real PIL image with a sensible size."""
    return (
        isinstance(image, Image.Image)
        and 0 < image.width <= MAX_IMAGE_SIDE
        and 0 < image.height <= MAX_IMAGE_SIDE
    )


def preprocess(image: Image.Image, transform=None) -> torch.Tensor:
    """Turn one image into a batch tensor of shape [1, 3, 224, 224]."""
    if not validate_image(image):
        raise ValueError(f"Please use a valid image no larger than {MAX_IMAGE_SIDE} x {MAX_IMAGE_SIDE} pixels.")
    transform = transform or evaluation_transform()
    # convert("RGB"): greyscale or transparent PNGs become the 3 colour channels ResNet18 expects.
    return transform(image.convert("RGB")).unsqueeze(0)


def load_checkpoint(path: Path = CHECKPOINT_PATH):
    """Rebuild the model, load the saved weights, and return (model, transform, config)."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Run `python train.py` first.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE).eval()
    return model, evaluation_transform(), checkpoint["config"]


def predict(image: Image.Image, model: nn.Module, transform=None, top_k: int = 3) -> list[dict]:
    """Return the top_k classes as [{"class_name": ..., "confidence": 0..1}, ...], most likely first."""
    batch = preprocess(image, transform).to(DEVICE)
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1)[0]
    top_probabilities, top_indices = probabilities.topk(k=min(top_k, len(CLASS_NAMES)))
    return [
        {"class_name": CLASS_NAMES[index], "confidence": round(float(prob), 4)}
        for prob, index in zip(top_probabilities.tolist(), top_indices.tolist())
    ]


if __name__ == "__main__":
    model, transform, config = load_checkpoint()
    print(f"Loaded {config['experiment']} (epoch {config['best_epoch']}, "
          f"validation accuracy {config['best_validation_accuracy']:.1%})")
    for image_path in sys.argv[1:] or sorted(str(p) for p in (ROOT / "sample_images").glob("*.png")):
        with Image.open(image_path) as image:
            top = predict(image, model, transform)
        print(f"{Path(image_path).name:16s} -> {top[0]['class_name']:10s} {top[0]['confidence']:.1%}   "
              + ", ".join(f"{p['class_name']} {p['confidence']:.0%}" for p in top[1:]))
