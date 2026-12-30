"""
Helmet Violation Checker - train.py
===================================
Transfer learning: a pretrained ResNet18 adapted to say whether a photo shows a helmet violation.

  no_violation (0): every rider in the photo wears a helmet
  violation    (1): at least one rider has no helmet

Data: "Bike Helmet Detection" v2 by Syed Salman Reza (Roboflow, Public Domain), Pascal VOC export.
Put the downloaded zip in data/ (see README), then run:
  python train.py                 # full run (~60-75 min on a laptop CPU)
  python train.py --quick         # tiny smoke run (~3 min) to check everything works

What it does, in order:
1. Read every photo's boxes ("With Helmet" / "Without Helmet") and turn them into ONE label per photo.
2. Use the dataset's own train / valid / test split, after checking that no original photo
   (or any augmented copy of it) appears in more than one split.
3. Report a majority-class baseline on the validation set.
4. Train four experiments, each adding ONE idea to the previous one (see EXPERIMENTS):
     1_frozen_224   - only the new 2-class head learns (224 px)
     2_layer4_224   - + fine-tune ResNet18's last block (layer4)
     3_layer34_224  - + fine-tune layer3 too, two learning rates, cosine schedule, label smoothing
     4_layer34_288  - + bigger 288 px input so small helmets keep more detail
5. Keep the best epoch of each run by validation macro F1, then pick the best run (validation only).
6. Evaluate the held-out test set ONCE with that checkpoint, and save curves, a confusion matrix,
   class-wise metrics, predictions, errors and accuracy by number of riders into artifacts/.
"""

from pathlib import Path
import argparse
import copy
import csv
import json
import random
import re
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile

import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from inference import CHECKPOINT_PATH, CLASS_NAMES, IMAGE_SIZE, build_model, evaluation_transform, normalize

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
VOC_DIR = DATA_DIR / "helmet_voc"
ARTIFACTS = ROOT / "artifacts"
DOCS = ROOT / "docs"  # committed copies of the result charts/numbers (no data, no checkpoint)
SPLITS = {"train": "train", "validation": "valid", "test": "test"}  # our name -> folder name in the export

SEED = 42
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32

# Each experiment adds ONE idea to the one before it, so we can see which change helped.
# All of them are compared on the validation set only; the test set is opened once at the end.
EXPERIMENTS = [
    # 1. Only the new 2-class head learns; ResNet18 stays exactly as pretrained.
    {"name": "1_frozen_224", "unfreeze": [], "image_size": 224, "epochs": 6,
     "head_lr": 5e-4, "backbone_lr": 0.0, "cosine": False, "label_smoothing": 0.0},
    # 2. + fine-tune the last block (layer4).
    {"name": "2_layer4_224", "unfreeze": ["layer4"], "image_size": 224, "epochs": 6,
     "head_lr": 5e-4, "backbone_lr": 5e-4, "cosine": False, "label_smoothing": 0.0},
    # 3. + fine-tune layer3 too, smaller learning rate for pretrained layers, cosine schedule, label smoothing.
    {"name": "3_layer34_224", "unfreeze": ["layer3", "layer4"], "image_size": 224, "epochs": 8,
     "head_lr": 1e-3, "backbone_lr": 1e-4, "cosine": True, "label_smoothing": 0.1},
    # 4. + bigger input (288 px) so small helmets keep more detail.
    {"name": "4_layer34_288", "unfreeze": ["layer3", "layer4"], "image_size": 288, "epochs": 8,
     "head_lr": 1e-3, "backbone_lr": 1e-4, "cosine": True, "label_smoothing": 0.1},
]


# ---------------------------------------------------------------- data
def original_name(image_path: Path) -> str:
    """Roboflow names files '<original>_png_jpg.rf.<hash>.jpg'; augmented copies share '<original>'."""
    return re.sub(r"(_png)?(_jpg)?\.rf\.[0-9a-f]+$", "", image_path.stem)


def read_voc_folder(folder: Path) -> list[dict]:
    """One record per photo: path, label, rider counts. Photos with no boxes are skipped
    (they appear only in the train folder, where augmentation cropped every rider out)."""
    records = []
    for xml_path in sorted(folder.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        names = [obj.findtext("name") for obj in root.iter("object")]
        if not names:
            continue
        image_path = folder / root.findtext("filename")
        records.append({
            "path": image_path,
            "original": original_name(image_path),
            "with_helmet": names.count("With Helmet"),
            "without_helmet": names.count("Without Helmet"),
            "label": int("Without Helmet" in names),
        })
    return records


def check_no_leakage(splits: dict[str, list[dict]]) -> None:
    """Stop if the same original photo appears in two splits (that would make test scores look too good)."""
    originals = {name: {r["original"] for r in records} for name, records in splits.items()}
    names = list(originals)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = originals[a] & originals[b]
            if shared:
                raise ValueError(f"Data leakage: {len(shared)} photos are in both {a} and {b}, e.g. {sorted(shared)[:3]}")


def find_voc_dir() -> Path:
    """Use data/helmet_voc/ if it exists, otherwise unzip the Roboflow zip found in data/."""
    if (VOC_DIR / "train").exists():
        return VOC_DIR
    zips = sorted(DATA_DIR.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(
            "No dataset found. Download 'Bike Helmet Detection' (Pascal VOC format) from Roboflow and put the "
            "zip in data/. See README.md, section 'Get the data'."
        )
    with zipfile.ZipFile(zips[0]) as archive:
        archive.extractall(VOC_DIR)
    return VOC_DIR


def load_splits() -> dict[str, list[dict]]:
    voc_dir = find_voc_dir()
    splits = {name: read_voc_folder(voc_dir / folder) for name, folder in SPLITS.items()}
    check_no_leakage(splits)
    return splits


class PhotoDataset(Dataset):
    """Load photos from disk and apply a transform; the label comes from the record."""

    def __init__(self, records: list[dict], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, record["label"]


def training_transform(image_size: int = IMAGE_SIZE):
    """Light extra augmentation for training only. Validation/test use the clean evaluation transform."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize(),
    ])


# ---------------------------------------------------------------- training
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, device, loss_function):
    """Average loss, accuracy, macro F1, labels, predictions and probabilities (no weight updates)."""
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
    macro_f1 = float(f1_score(labels_all, preds, average="macro", zero_division=0))
    return total_loss / len(labels_all), accuracy, macro_f1, labels_all, preds.tolist(), probs


def set_train_mode(model, unfrozen: list[str]) -> None:
    """Only the trainable parts go into train mode; frozen layers stay in eval mode so their
    BatchNorm running statistics are not changed by our small dataset."""
    model.eval()
    model.fc.train()
    for layer_name in unfrozen:
        getattr(model, layer_name).train()


def make_loaders(splits, image_size: int) -> dict:
    generator = torch.Generator().manual_seed(SEED)
    return {
        "train": DataLoader(PhotoDataset(splits["train"], training_transform(image_size)),
                            batch_size=TRAIN_BATCH_SIZE, shuffle=True, generator=generator),
        "validation": DataLoader(PhotoDataset(splits["validation"], evaluation_transform(image_size)),
                                 batch_size=EVAL_BATCH_SIZE),
    }


def run_experiment(experiment, splits, epochs, device):
    """Train one experiment and return its history and the best-validation state_dict."""
    seed_everything(SEED)
    loaders = make_loaders(splits, experiment["image_size"])
    model = build_model(pretrained=True)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    backbone_parameters = []
    for layer_name in experiment["unfreeze"]:
        for parameter in getattr(model, layer_name).parameters():
            parameter.requires_grad = True
            backbone_parameters.append(parameter)
    model.to(device)

    # Two learning rates: the new head can learn fast; pretrained layers move slowly so we
    # don't wipe out what they learned from ImageNet.
    groups = [{"params": list(model.fc.parameters()), "lr": experiment["head_lr"]}]
    if backbone_parameters:
        groups.append({"params": backbone_parameters, "lr": experiment["backbone_lr"]})
    optimizer = torch.optim.AdamW(groups)
    # Cosine schedule: start with the full learning rate and lower it smoothly towards 0 by the last epoch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if experiment["cosine"] else None
    # Label smoothing: train towards 95%/5% instead of 100%/0%, so the model isn't over-sure.
    train_loss_function = nn.CrossEntropyLoss(label_smoothing=experiment["label_smoothing"])
    loss_function = nn.CrossEntropyLoss()  # plain loss for validation, so all experiments are comparable
    trainable = [p for p in model.parameters() if p.requires_grad]
    history = []
    best = {"val_macro_f1": -1.0, "val_loss": float("inf"), "epoch": 0, "state_dict": None}

    for epoch in range(1, epochs + 1):
        started = time.time()
        set_train_mode(model, experiment["unfreeze"])
        total_loss, correct, rows = 0.0, 0, 0
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            scores = model(images)
            loss = train_loss_function(scores, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (scores.argmax(dim=1) == labels).sum().item()
            rows += labels.size(0)
        if scheduler:
            scheduler.step()

        val_loss, val_accuracy, val_f1, *_ = evaluate(model, loaders["validation"], device, loss_function)
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / rows, 4),
            "train_accuracy": round(correct / rows, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_accuracy, 4),
            "val_macro_f1": round(val_f1, 4),
            "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        print(f"  [{experiment['name']}] epoch {epoch}: train_loss={row['train_loss']:.3f} "
              f"train_acc={row['train_accuracy']:.1%} val_loss={row['val_loss']:.3f} "
              f"val_acc={row['val_accuracy']:.1%} val_macroF1={row['val_macro_f1']:.3f} ({row['seconds']}s)", flush=True)

        # Best = highest validation macro F1; ties go to the lower validation loss.
        if (val_f1, -val_loss) > (best["val_macro_f1"], -best["val_loss"]):
            best = {"val_macro_f1": val_f1, "val_loss": val_loss, "val_accuracy": val_accuracy, "epoch": epoch,
                    "state_dict": copy.deepcopy(model.state_dict())}

    return {"name": experiment["name"], "settings": {k: v for k, v in experiment.items() if k != "name"},
            "history": history,
            "best_epoch": best["epoch"], "best_val_macro_f1": round(best["val_macro_f1"], 4),
            "best_val_accuracy": round(best["val_accuracy"], 4), "best_val_loss": round(best["val_loss"], 4),
            "trainable_parameters": sum(p.numel() for p in trainable), "state_dict": best["state_dict"]}


# ---------------------------------------------------------------- reporting
def plot_learning_curves(results, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [("loss", "Loss (lower is better)", "Cross-entropy loss"),
              ("accuracy", "Accuracy (higher is better)", "Accuracy"),
              ("macro_f1", "Validation macro F1 (used to pick the model)", "Macro F1")]
    for result, color in zip(results, ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
        epochs = [row["epoch"] for row in result["history"]]
        for ax, (key, _, _) in zip(axes, panels):
            if key != "macro_f1":
                ax.plot(epochs, [r[f"train_{key}"] for r in result["history"]], "--", color=color,
                        label=f"{result['name']} train")
            ax.plot(epochs, [r[f"val_{key}"] for r in result["history"]], "-", color=color,
                    label=f"{result['name']} validation")
    for ax, (key, title, ylabel) in zip(axes, panels):
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        if key != "loss":
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_xticks(epochs)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_examples(rows, title, path: Path) -> None:
    """Grid of test photos with true label, prediction and confidence."""
    if not rows:
        return
    columns = min(4, len(rows))
    lines = int(np.ceil(len(rows) / columns))
    figure, axes = plt.subplots(lines, columns, figsize=(3.4 * columns, 3.7 * lines))
    for ax, row in zip(np.atleast_1d(axes).ravel(), rows):
        with Image.open(row["path"]) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"true: {row['actual']} | pred: {row['predicted']} ({row['confidence']:.0%})\n"
                     f"riders: {row['with_helmet']} with, {row['without_helmet']} without helmet", fontsize=8)
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def rider_group(row: dict) -> str:
    riders = row["with_helmet"] + row["without_helmet"]
    return "1 rider" if riders == 1 else "2-3 riders" if riders <= 3 else "4+ riders"


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Train the helmet violation model.")
    parser.add_argument("--quick", action="store_true", help="tiny smoke run: 200 training photos, 1 epoch each")
    parser.add_argument("--only", choices=[e["name"] for e in EXPERIMENTS],
                        help="train just one experiment, e.g. the selected one, to reproduce the checkpoint faster")
    args = parser.parse_args()
    experiments = [e for e in EXPERIMENTS if args.only in (None, e["name"])]

    started = time.time()
    seed_everything(SEED)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | torch {torch.__version__} | torchvision {torchvision.__version__}", flush=True)

    splits = load_splits()
    if args.quick:
        splits["train"] = random.Random(SEED).sample(splits["train"], 200)
    split_info = {
        name: {"photos": len(records),
               "distinct_originals": len({r["original"] for r in records}),
               "violation": sum(r["label"] for r in records),
               "no_violation": sum(1 - r["label"] for r in records)}
        for name, records in splits.items()
    }
    print("splits:", json.dumps(split_info), flush=True)

    # Baseline: always predict the most common label in the TRAINING split, scored on validation.
    train_labels = [r["label"] for r in splits["train"]]
    majority = max(set(train_labels), key=train_labels.count)
    val_labels = [r["label"] for r in splits["validation"]]
    baseline_preds = [majority] * len(val_labels)
    baseline = {
        "rule": f"always predict '{CLASS_NAMES[majority]}' (most common label in training)",
        "validation_accuracy": round(sum(p == y for p, y in zip(baseline_preds, val_labels)) / len(val_labels), 4),
        "validation_macro_f1": round(float(f1_score(val_labels, baseline_preds, average="macro", zero_division=0)), 4),
    }
    print(f"baseline on validation: {baseline}", flush=True)

    results = []
    for experiment in experiments:
        print(f"\nTraining {experiment['name']} ...", flush=True)
        epochs = 1 if args.quick else experiment["epochs"]
        results.append(run_experiment(experiment, splits, epochs, device))

    # Model selection uses validation results only. The test set has not been touched yet.
    winner = max(results, key=lambda r: (r["best_val_macro_f1"], -r["best_val_loss"]))
    print(f"\nSelected: {winner['name']} (epoch {winner['best_epoch']}, "
          f"validation macro F1 {winner['best_val_macro_f1']:.3f})", flush=True)

    settings = winner["settings"]
    config = {
        "experiment": winner["name"],
        "unfrozen_layers": settings["unfreeze"],
        "image_size": settings["image_size"],
        "best_epoch": winner["best_epoch"],
        "best_validation_macro_f1": winner["best_val_macro_f1"],
        "best_validation_accuracy": winner["best_val_accuracy"],
        "best_validation_loss": winner["best_val_loss"],
        "selection_rule": "highest validation macro F1 (ties: lower validation loss), across all epochs of all runs",
        "architecture": "ResNet18 (ImageNet weights) + new Linear(512, 2) head",
        "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "trainable_parameters": winner["trainable_parameters"],
        "loss": f"CrossEntropyLoss (label_smoothing={settings['label_smoothing']} while training)",
        "optimizer": "AdamW",
        "head_learning_rate": settings["head_lr"],
        "backbone_learning_rate": settings["backbone_lr"],
        "cosine_schedule": settings["cosine"],
        "train_batch_size": TRAIN_BATCH_SIZE,
        "epochs": 1 if args.quick else settings["epochs"],
        "seed": SEED,
        "device": str(device),
        # str(): torch.__version__ is a TorchVersion object, which the safe weights_only loader refuses.
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "splits": split_info,
        "class_names": CLASS_NAMES,
        "inference_transform": f"Resize(({settings['image_size']}, {settings['image_size']})) -> ToTensor "
                               "-> Normalize(ImageNet mean/std)",
    }
    torch.save({"state_dict": winner["state_dict"], "config": config}, CHECKPOINT_PATH)
    (ARTIFACTS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot_learning_curves(results, ARTIFACTS / "learning_curves.png")

    # Held-out test: evaluated ONCE, with the selected checkpoint and the clean transform.
    model = build_model(pretrained=False)
    model.load_state_dict(winner["state_dict"])
    model.to(device)
    test_loader = DataLoader(PhotoDataset(splits["test"], evaluation_transform(settings["image_size"])),
                             batch_size=EVAL_BATCH_SIZE)
    test_loss, test_accuracy, test_f1, actual, predicted, probs = evaluate(
        model, test_loader, device, nn.CrossEntropyLoss())
    report = classification_report(actual, predicted, labels=[0, 1], target_names=CLASS_NAMES,
                                   zero_division=0, output_dict=True)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    print(f"\nHELD-OUT TEST accuracy: {test_accuracy:.1%} | macro F1 {test_f1:.3f} (loss {test_loss:.3f})")
    print(classification_report(actual, predicted, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0))

    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    display.plot(cmap="Blues", colorbar=False)
    plt.title("Held-out test confusion matrix")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png", dpi=110)
    plt.close()

    rows = []
    for position, record in enumerate(splits["test"]):
        rows.append({
            "file": record["path"].name,
            "path": record["path"],
            "actual": CLASS_NAMES[actual[position]],
            "predicted": CLASS_NAMES[predicted[position]],
            "confidence": round(float(probs[position].max()), 4),
            "prob_violation": round(float(probs[position][1]), 4),
            "with_helmet": record["with_helmet"],
            "without_helmet": record["without_helmet"],
            "correct": actual[position] == predicted[position],
        })
    with (ARTIFACTS / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        fields = [k for k in rows[0] if k != "path"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    false_alarms = sorted((r for r in rows if r["actual"] == "no_violation" and not r["correct"]), key=lambda r: -r["confidence"])
    missed = sorted((r for r in rows if r["actual"] == "violation" and not r["correct"]), key=lambda r: -r["confidence"])
    plot_examples(false_alarms[:4] + missed[:4], "Mistakes on the held-out test set (false alarms first, then missed violations)",
                  ARTIFACTS / "test_errors.png")
    correct_rows = [r for r in rows if r["correct"]]
    plot_examples(correct_rows[:: max(1, len(correct_rows) // 8)][:8], "Correct predictions (held-out test)",
                  ARTIFACTS / "test_correct.png")

    by_riders = {}
    for group in ("1 rider", "2-3 riders", "4+ riders"):
        group_rows = [r for r in rows if rider_group(r) == group]
        if group_rows:
            by_riders[group] = {"photos": len(group_rows),
                                "accuracy": round(sum(r["correct"] for r in group_rows) / len(group_rows), 3)}
    strip = lambda r: {k: v for k, v in r.items() if k != "path"}  # noqa: E731
    metrics = {
        "baseline": baseline,
        "experiments": [{k: v for k, v in r.items() if k != "state_dict"} for r in results],
        "selected": config,
        "test": {
            "accuracy": round(test_accuracy, 4),
            "macro_f1": round(test_f1, 4),
            "loss": round(test_loss, 4),
            "per_class": {name: {m: round(report[name][m], 3) for m in ("precision", "recall", "f1-score", "support")}
                          for name in CLASS_NAMES},
            "confusion_matrix": matrix.tolist(),
            "false_alarms": len(false_alarms),
            "missed_violations": len(missed),
            "accuracy_by_riders": by_riders,
            "example_false_alarms": [strip(r) for r in false_alarms[:4]],
            "example_missed_violations": [strip(r) for r in missed[:4]],
        },
        "runtime_minutes": round((time.time() - started) / 60, 1),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Copy the small result files (charts + numbers, no data or checkpoint) into docs/ so they can be
    # committed and shown in the README and the online app. Skipped for smoke runs.
    if not args.quick and args.only is None:
        DOCS.mkdir(exist_ok=True)
        for name in ("metrics.json", "config.json", "learning_curves.png", "confusion_matrix.png",
                     "test_errors.png", "test_correct.png"):
            shutil.copy(ARTIFACTS / name, DOCS / name)
    print(f"accuracy by number of riders: {by_riders}")
    print(f"Saved checkpoint, config, curves, confusion matrix and predictions to {ARTIFACTS} "
          f"({metrics['runtime_minutes']} min)")


if __name__ == "__main__":
    main()
