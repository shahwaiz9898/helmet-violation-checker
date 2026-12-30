"""
Prediction Studio - train.py
============================
Transfer learning: a pretrained ResNet18 adapted to 10 CIFAR-10 classes.

Run:
  python train.py                 # full run (~5-10 min on a laptop CPU)
  python train.py --quick         # tiny smoke run (~1-2 min) to check everything works

What it does, in order:
1. Load the CIFAR-10 classroom subset (downloaded once into data/ if missing).
2. Split it into balanced train / validation / held-out test sets (seed 42).
3. Report a majority-class baseline on the validation set.
4. Train two experiments that differ in ONE setting:
     frozen_backbone  - only the new 10-class head learns
     finetune_layer4  - the head AND ResNet18's last block (layer4) learn
5. Keep the best epoch of each run by validation accuracy, then pick the better run (validation only).
6. Evaluate the held-out test set ONCE with that checkpoint, and save curves, a confusion matrix,
   class-wise metrics, predictions and the most confident mistakes into artifacts/.
"""

from pathlib import Path
import argparse
import copy
import csv
import json
import random
import time
import urllib.request
import zipfile

import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.models import ResNet18_Weights

from inference import CHECKPOINT_PATH, CLASS_NAMES, build_model, evaluation_transform

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
ZIP_PATH = DATA_DIR / "cifar10_classroom_subset.zip"
NPZ_PATH = DATA_DIR / "cifar10_subset.npz"
# The same small, balanced CIFAR-10 subset your trainer bundles with the Week 4 class code.
DATA_URL = ("https://raw.githubusercontent.com/ZafarAli110/ned-ai-bootcamp/main/"
            "week4/day1/03_cnns/data/cifar10_classroom_subset.zip")

SEED = 42
LEARNING_RATE = 0.0005
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64

# The two experiments differ in one controlled setting: whether layer4 is fine-tuned.
EXPERIMENTS = [
    {"name": "frozen_backbone", "fine_tune": False},
    {"name": "finetune_layer4", "fine_tune": True},
]


# ---------------------------------------------------------------- data
class ArrayImageDataset(Dataset):
    """Wrap NumPy RGB arrays so torchvision transforms run on each image."""

    def __init__(self, images: np.ndarray, targets: list[int], transform):
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return self.transform(Image.fromarray(self.images[index])), self.targets[index]


def load_cifar_subset():
    """Download (once) and unzip the classroom subset, then return its 4 arrays."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print("Downloading the CIFAR-10 classroom subset (~4 MB)...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
    if not NPZ_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(DATA_DIR)
    bundle = np.load(NPZ_PATH, allow_pickle=False)
    return (bundle["train_images"], bundle["train_labels"].tolist(),
            bundle["test_images"], bundle["test_labels"].tolist())


def make_splits(train_labels: list[int], test_labels: list[int], per_class: int, seed: int = SEED):
    """Balanced, stratified split: 3*per_class train + per_class validation per class from the
    training pool, and per_class test images per class from the separate test pool."""
    rng = random.Random(seed)
    train_idx, val_idx, test_idx = [], [], []
    for class_id in range(len(CLASS_NAMES)):
        pool = [i for i, label in enumerate(train_labels) if label == class_id]
        chosen = rng.sample(pool, per_class * 4)
        train_idx += chosen[: per_class * 3]
        val_idx += chosen[per_class * 3:]
        test_pool = [i for i, label in enumerate(test_labels) if label == class_id]
        test_idx += rng.sample(test_pool, per_class)
    rng.shuffle(train_idx)
    return train_idx, val_idx, test_idx


def training_transform():
    """Light augmentation for training only; validation/test use the clean evaluation transform."""
    weights_transform = ResNet18_Weights.DEFAULT.transforms()
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(weights_transform.mean, weights_transform.std),
    ])


# ---------------------------------------------------------------- training
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, device, loss_function):
    """Average loss, accuracy, labels, predictions and probabilities on a loader (no weight updates)."""
    model.eval()
    total_loss, labels_all, probs_all = 0.0, [], []
    with torch.no_grad():
        for images, labels in loader:
            scores = model(images.to(device))
            total_loss += loss_function(scores, labels.to(device)).item() * labels.size(0)
            probs_all.append(torch.softmax(scores, dim=1).cpu())
            labels_all += labels.tolist()
    probs = torch.cat(probs_all).numpy()
    preds = probs.argmax(axis=1)
    accuracy = float((preds == np.array(labels_all)).mean())
    return total_loss / len(labels_all), accuracy, labels_all, preds.tolist(), probs


def set_train_mode(model, fine_tune: bool) -> None:
    """Only the trainable parts go into train mode; frozen layers stay in eval mode so their
    BatchNorm running statistics are not changed by our small dataset."""
    model.eval()
    model.fc.train()
    if fine_tune:
        model.layer4.train()


def run_experiment(experiment, loaders, epochs, device):
    """Train one experiment and return its history and the best-validation state_dict."""
    seed_everything(SEED)
    model = build_model(pretrained=True)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    if experiment["fine_tune"]:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    history, best = [], {"val_accuracy": -1.0, "val_loss": float("inf"), "epoch": 0, "state_dict": None}

    for epoch in range(1, epochs + 1):
        started = time.time()
        set_train_mode(model, experiment["fine_tune"])
        total_loss, correct, rows = 0.0, 0, 0
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            scores = model(images)
            loss = loss_function(scores, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (scores.argmax(dim=1) == labels).sum().item()
            rows += labels.size(0)

        val_loss, val_accuracy, *_ = evaluate(model, loaders["val"], device, loss_function)
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / rows, 4),
            "train_accuracy": round(correct / rows, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_accuracy, 4),
            "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        print(f"  [{experiment['name']}] epoch {epoch}: train_loss={row['train_loss']:.3f} "
              f"train_acc={row['train_accuracy']:.1%} val_loss={row['val_loss']:.3f} "
              f"val_acc={row['val_accuracy']:.1%} ({row['seconds']}s)")

        # Best = highest validation accuracy; ties go to the lower validation loss.
        if (val_accuracy, -val_loss) > (best["val_accuracy"], -best["val_loss"]):
            best = {"val_accuracy": val_accuracy, "val_loss": val_loss, "epoch": epoch,
                    "state_dict": copy.deepcopy(model.state_dict())}

    trainable_count = sum(p.numel() for p in trainable)
    return {"name": experiment["name"], "fine_tune": experiment["fine_tune"], "history": history,
            "best_epoch": best["epoch"], "best_val_accuracy": round(best["val_accuracy"], 4),
            "best_val_loss": round(best["val_loss"], 4), "trainable_parameters": trainable_count,
            "state_dict": best["state_dict"]}


# ---------------------------------------------------------------- reporting
def plot_learning_curves(results, path: Path) -> None:
    figure, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(11, 4))
    for result, color in zip(results, ["tab:blue", "tab:orange"]):
        epochs = [row["epoch"] for row in result["history"]]
        loss_ax.plot(epochs, [r["train_loss"] for r in result["history"]], "--", color=color,
                     label=f"{result['name']} train")
        loss_ax.plot(epochs, [r["val_loss"] for r in result["history"]], "-", color=color,
                     label=f"{result['name']} validation")
        acc_ax.plot(epochs, [r["train_accuracy"] for r in result["history"]], "--", color=color,
                    label=f"{result['name']} train")
        acc_ax.plot(epochs, [r["val_accuracy"] for r in result["history"]], "-", color=color,
                    label=f"{result['name']} validation")
    loss_ax.set(title="Loss (lower is better)", xlabel="Epoch", ylabel="Cross-entropy loss")
    acc_ax.set(title="Accuracy (higher is better)", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    for ax in (loss_ax, acc_ax):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_xticks(epochs)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_examples(images, rows, title, path: Path) -> None:
    """Grid of test images with their true label, prediction and confidence."""
    if not rows:
        return
    columns = min(4, len(rows))
    figure, axes = plt.subplots(int(np.ceil(len(rows) / columns)), columns, figsize=(3 * columns, 3.3 * np.ceil(len(rows) / columns)))
    for ax, row in zip(np.atleast_1d(axes).ravel(), rows):
        ax.imshow(images[row["dataset_index"]])
        ax.set_title(f"true: {row['actual']}\npred: {row['predicted']} ({row['confidence']:.0%})", fontsize=9)
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CIFAR-10 transfer-learning model.")
    parser.add_argument("--per-class", type=int, default=30, help="validation/test images per class")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--quick", action="store_true", help="tiny smoke run: 10 per class, 1 epoch")
    args = parser.parse_args()
    if args.quick:
        args.per_class, args.epochs = 10, 1

    started = time.time()
    seed_everything(SEED)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | torch {torch.__version__} | torchvision {torchvision.__version__}")

    train_images, train_labels, test_images, test_labels = load_cifar_subset()
    train_idx, val_idx, test_idx = make_splits(train_labels, test_labels, args.per_class)
    split_sizes = {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)}
    print(f"split sizes: {split_sizes}")

    train_set = ArrayImageDataset(train_images, train_labels, training_transform())
    clean_train_set = ArrayImageDataset(train_images, train_labels, evaluation_transform())
    test_set = ArrayImageDataset(test_images, test_labels, evaluation_transform())
    generator = torch.Generator().manual_seed(SEED)
    loaders = {
        "train": DataLoader(Subset(train_set, train_idx), batch_size=TRAIN_BATCH_SIZE, shuffle=True,
                            generator=generator),
        "val": DataLoader(Subset(clean_train_set, val_idx), batch_size=EVAL_BATCH_SIZE),
        "test": DataLoader(Subset(test_set, test_idx), batch_size=EVAL_BATCH_SIZE),
    }

    # Baseline: always predict the most common class in the TRAINING split, scored on validation.
    train_split_labels = [train_labels[i] for i in train_idx]
    majority_class = max(set(train_split_labels), key=train_split_labels.count)
    val_labels = [train_labels[i] for i in val_idx]
    baseline_accuracy = sum(label == majority_class for label in val_labels) / len(val_labels)
    print(f"majority-class baseline on validation: {baseline_accuracy:.1%} "
          f"(always '{CLASS_NAMES[majority_class]}')")

    results = []
    for experiment in EXPERIMENTS:
        print(f"\nTraining {experiment['name']} ...")
        results.append(run_experiment(experiment, loaders, args.epochs, device))

    # Model selection uses validation results only. The test set has not been touched yet.
    winner = max(results, key=lambda r: (r["best_val_accuracy"], -r["best_val_loss"]))
    print(f"\nSelected: {winner['name']} (epoch {winner['best_epoch']}, "
          f"validation accuracy {winner['best_val_accuracy']:.1%})")

    config = {
        "experiment": winner["name"],
        "fine_tune_layer4": winner["fine_tune"],
        "best_epoch": winner["best_epoch"],
        "best_validation_accuracy": winner["best_val_accuracy"],
        "best_validation_loss": winner["best_val_loss"],
        "selection_rule": "highest validation accuracy (ties: lower validation loss), across all epochs of both runs",
        "architecture": "ResNet18 (ImageNet weights) + new Linear(512, 10) head",
        "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "trainable_parameters": winner["trainable_parameters"],
        "loss": "CrossEntropyLoss",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "epochs": args.epochs,
        "seed": SEED,
        "device": str(device),
        # str(): torch.__version__ is a TorchVersion object, which the safe weights_only loader refuses.
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "split_sizes": split_sizes,
        "class_names": CLASS_NAMES,
        "inference_transform": "Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize(ImageNet mean/std)",
    }
    torch.save({"state_dict": winner["state_dict"], "config": config}, CHECKPOINT_PATH)
    (ARTIFACTS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot_learning_curves(results, ARTIFACTS / "learning_curves.png")

    # Held-out test: evaluated ONCE, with the selected checkpoint and the clean transform.
    model = build_model(pretrained=False)
    model.load_state_dict(winner["state_dict"])
    model.to(device)
    test_loss, test_accuracy, actual, predicted, probs = evaluate(model, loaders["test"], device, nn.CrossEntropyLoss())
    report = classification_report(actual, predicted, labels=list(range(10)), target_names=CLASS_NAMES,
                                   zero_division=0, output_dict=True)
    matrix = confusion_matrix(actual, predicted, labels=list(range(10)))
    print(f"\nHELD-OUT TEST accuracy: {test_accuracy:.1%} (loss {test_loss:.3f})")
    print(classification_report(actual, predicted, labels=list(range(10)), target_names=CLASS_NAMES, zero_division=0))

    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    display.plot(xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title("Held-out test confusion matrix")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png", dpi=110)
    plt.close()

    rows = []
    for position, dataset_index in enumerate(test_idx):
        rows.append({
            "test_row": position,
            "dataset_index": dataset_index,
            "actual": CLASS_NAMES[actual[position]],
            "predicted": CLASS_NAMES[predicted[position]],
            "confidence": round(float(probs[position].max()), 4),
            "correct": actual[position] == predicted[position],
        })
    with (ARTIFACTS / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    mistakes = sorted((r for r in rows if not r["correct"]), key=lambda r: -r["confidence"])
    correct_rows = sorted((r for r in rows if r["correct"]), key=lambda r: -r["confidence"])
    plot_examples(test_images, mistakes[:8], "Most confident mistakes (held-out test)", ARTIFACTS / "test_errors.png")
    plot_examples(test_images, correct_rows[:: max(1, len(correct_rows) // 8)][:8],
                  "Correct predictions (held-out test)", ARTIFACTS / "test_correct.png")

    confused = sorted(
        ({"actual": CLASS_NAMES[i], "predicted": CLASS_NAMES[j], "count": int(matrix[i, j])}
         for i in range(10) for j in range(10) if i != j and matrix[i, j] > 0),
        key=lambda c: -c["count"],
    )
    metrics = {
        "baseline": {"rule": f"always predict '{CLASS_NAMES[majority_class]}'",
                     "validation_accuracy": round(baseline_accuracy, 4)},
        "experiments": [{k: v for k, v in r.items() if k != "state_dict"} for r in results],
        "selected": config,
        "test": {
            "accuracy": round(test_accuracy, 4),
            "loss": round(test_loss, 4),
            "macro_f1": round(report["macro avg"]["f1-score"], 4),
            "per_class": {name: {m: round(report[name][m], 3) for m in ("precision", "recall", "f1-score", "support")}
                          for name in CLASS_NAMES},
            "confusion_matrix": matrix.tolist(),
            "most_confused_pairs": confused[:8],
            "most_confident_mistakes": mistakes[:8],
        },
        "runtime_minutes": round((time.time() - started) / 60, 1),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved checkpoint, config, curves, confusion matrix and predictions to {ARTIFACTS} "
          f"({metrics['runtime_minutes']} min)")


if __name__ == "__main__":
    main()
