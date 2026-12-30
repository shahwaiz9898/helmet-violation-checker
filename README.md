# 🪖 Helmet Violation Checker

A small, reproducible **transfer-learning** project (Week 4 Assignment, route: **Transfer learning**). A pretrained **ResNet18** is adapted to look at a photo of bike or scooter riders and say:

- ✅ **No violation**: every rider in the photo wears a helmet
- ❌ **Violation**: at least one rider has no helmet

The predictions are served through a **Streamlit** app where you pick an example photo or upload your own.

> **Teaching project only.** It must never be used for real traffic enforcement, fines or any decision about a person. See [Limitations and responsible use](#limitations-and-responsible-use).

---

## 1. The task

| | |
|---|---|
| **What it predicts** | Whether a photo shows a helmet violation (2 classes) |
| **One input** | One RGB photo (JPG/PNG) of one or more riders on a bicycle, scooter or motorbike |
| **Output** | `no_violation` or `violation`, plus the softmax probability of each |
| **Label 0: `no_violation`** | Every labelled rider in the photo wears a helmet |
| **Label 1: `violation`** | At least one labelled rider has no helmet |

The model looks at the **whole photo at once**. It does not draw boxes, so it cannot say *which* rider is missing a helmet.

## 2. Dataset

| | |
|---|---|
| **Name** | [Bike Helmet Detection](https://universe.roboflow.com/bike-helmets/bike-helmet-detection-2vdjo), version 2 ("more preprocessing / augmentation"), Pascal VOC export |
| **Author** | Curated and annotated by Syed Salman Reza (Roboflow Universe) |
| **Licence** | **Public Domain** (stated in the export's `README.dataset.txt`) |
| **Original annotations** | Bounding boxes with 2 classes: `With Helmet`, `Without Helmet` (riders only; pedestrians are not boxed) |
| **Our labels** | One label per photo: `violation` if **any** box is `Without Helmet`, otherwise `no_violation` |
| **Photo content** | Public photos of cyclists, scooter and motorbike riders, many countries and settings, resized by Roboflow to 416×416 |

**Privacy:** the photos are public images published as a Public Domain dataset. No private photos of students, friends or other people were collected or used. The app does not store uploaded photos.

### Split

We keep the dataset's **own train / valid / test split**, which Roboflow made per original photo. In version 2, Roboflow made augmented versions (rotation ±30°, shear ±15°, blur) of the **training** photos only, so each original training photo appears 3, 6 or 9 times. Validation and test photos appear once each.

| Split | Photos | Original photos | violation | no_violation |
|---|---:|---:|---:|---:|
| train | 3,417 | 440 | 1,995 | 1,422 |
| validation | 126 | 126 | 53 | 73 |
| test (held out) | 63 | 63 | 25 | 38 |

- 129 training photos with **no rider box** (Roboflow's augmentation cropped every rider out) are skipped.
- **Leakage check:** `train.py` stops with an error if any original photo (or an augmented copy of it) appears in two splits. A separate pixel-level check (8×8 thumbnails) also found **0** validation/test photos that match a training photo.
- The **test set was used once**, after the model and all settings had been chosen on the validation set.

### Preprocessing and augmentation

| Stage | Transform |
|---|---|
| Validation, test **and app/inference** | `Resize((S, S))` → `ToTensor` → `Normalize(ImageNet mean, std)`. The whole photo is resized with **no centre crop**, so riders at the edges are kept. `S` is the selected model's image size. |
| Training only (on top of Roboflow's copies) | `RandomResizedCrop(S, scale 0.75–1.0)` → `RandomHorizontalFlip` → `ColorJitter(brightness 0.2, contrast 0.2)` → `ToTensor` → `Normalize` |

`inference.py` rebuilds the exact evaluation transform from the image size saved in the checkpoint, so the app always preprocesses photos the same way as validation and test.

## 3. Setup

Requires Python 3.11+. CPU is enough (no GPU needed).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Get the data

The dataset is not committed to Git (`data/` is ignored). Roboflow needs a free account to download it:

1. Open https://universe.roboflow.com/bike-helmets/bike-helmet-detection-2vdjo
2. Click **Download Dataset**, sign in, choose version **v2**, format **Pascal VOC**, then **Download zip to computer**.
3. Put the zip (e.g. `Bike Helmet Detection.v2-more-preprocessing-augmentation.voc.zip`) in a folder called `data/` inside this project.

`train.py` unzips it into `data/helmet_voc/` the first time it runs. The pretrained ResNet18 weights (~45 MB) are downloaded automatically by torchvision on the first run.

## 4. Run

```bash
# 1. Train all experiments, pick the best on validation, evaluate the test set once (~60-75 min on CPU)
python train.py
#    (python train.py --quick  = 3-minute smoke run to check the setup)

# 2. Predict from the command line with the saved checkpoint
python inference.py                         # all photos in sample_images/
python inference.py path/to/photo.jpg       # your own photo

# 3. Start the web app (http://localhost:8501)
streamlit run app.py

# 4. Tests (no dataset or checkpoint needed)
pytest -v
```

`train.py` writes everything into `artifacts/` (ignored by Git): `best_model.pt`, `config.json`, `metrics.json`, `learning_curves.png`, `confusion_matrix.png`, `test_predictions.csv`, `test_errors.png`, `test_correct.png`.

### Try the app without training (recommended for reviewers)

You do **not** need the dataset or a training run to try the app. After the setup steps above:

```bash
streamlit run app.py
```

On first start, the app downloads the trained checkpoint (`best_model.pt`, 43 MB) from this repository's [**v1.0 Release**](https://github.com/shahwaiz9898/helmet-violation-checker/releases/tag/v1.0) into `artifacts/`. Then pick one of the 6 example photos or upload your own. The results tab uses the charts committed in `docs/`.

To reproduce the checkpoint faster, train only the selected experiment (~25 min): `python train.py --only 4_layer34_288`.

## 5. Baseline

| Baseline (validation) | Accuracy | Macro F1 |
|---|---:|---:|
| Always predict the most common **training** label (`violation`) | 42.1% | 0.30 |

The validation set has more `no_violation` photos (73 of 126), so always saying "violation" scores below 50%. Always saying "no violation" would score 57.9% (macro F1 0.37), which is still far below the trained models.

## 6. Model and training

**Architecture.** [ResNet18](https://arxiv.org/abs/1512.03385) pretrained on ImageNet (11.2 M parameters). Its 1,000-class output layer is replaced by a new `Linear(512 → 2)` layer for our 2 classes. ResNet18 is a convolutional network: early layers detect edges and textures, later layers (`layer3`, `layer4`) detect object parts such as heads, helmets and wheels.

**Experiments.** Each experiment adds **one idea** to the previous one. All were compared on the **validation set only**.

| # | Experiment | Trainable layers | Image size | Learning rate (head / backbone) | Extras | Epochs | Trainable params |
|---|---|---|---:|---|---|---:|---:|
| 1 | `1_frozen_224` | new head only | 224 | 5e-4 / – | – | 6 | 1,026 |
| 2 | `2_layer4_224` | head + `layer4` | 224 | 5e-4 / 5e-4 | – | 6 | 8.4 M |
| 3 | `3_layer34_224` | head + `layer3` + `layer4` | 224 | 1e-3 / 1e-4 | cosine schedule, label smoothing 0.1 | 8 | 10.5 M |
| 4 | `4_layer34_288` | head + `layer3` + `layer4` | **288** | 1e-3 / 1e-4 | cosine schedule, label smoothing 0.1 | 8 | 10.5 M |

| Setting | Value |
|---|---|
| Loss | Cross-entropy (with label smoothing 0.1 in experiments 3–4 during training; validation always uses plain cross-entropy so runs are comparable) |
| Optimizer | AdamW, two parameter groups (fast new head, slow pretrained layers) |
| Batch size | 16 (train), 32 (evaluation) |
| Frozen layers | Kept in eval mode so their BatchNorm statistics are not changed by our small dataset |
| Seed | 42 (Python, NumPy, PyTorch, DataLoader shuffling) |
| Device | CPU (laptop). Full run of all 4 experiments: **59 minutes** |
| Software | Python 3.14, PyTorch 2.16.0 (CPU), torchvision 0.29.2 |

## 7. Results

### Validation (used for every decision)

| Experiment | Best epoch | Val accuracy | **Val macro F1** |
|---|---:|---:|---:|
| Baseline (always "violation") | – | 42.1% | 0.296 |
| 1 · frozen, 224 px | 4 | 66.7% | 0.663 |
| 2 · + fine-tune layer4 | 6 | 77.0% | 0.753 |
| 3 · + layer3, two learning rates, cosine, label smoothing | 6 | 81.0% | 0.801 |
| **4 · + 288 px input (selected)** | **6** | **81.7%** | **0.802** |

### Learning curves and what they show

![Learning curves](docs/learning_curves.png)

- **Experiment 1 is underfitting.** Training and validation accuracy both stay around 66%, and the training loss hardly falls. A frozen ImageNet backbone plus one linear layer cannot separate "head with helmet" from "head without helmet", which is a small detail in a whole photo.
- **Fine-tuning fixes the underfitting but starts to overfit.** In experiments 2–4 training accuracy climbs to 89–98% while validation accuracy levels off around 77–82%. Validation loss stops improving after epoch 4–6 and then goes up and down. This gap is why we keep the **best validation epoch**, not the last one.
- **What helped:** fine-tuning `layer4` (+9 macro F1 points), then also `layer3` with a smaller learning rate for pretrained layers, a cosine schedule and label smoothing (+5 points). The bigger 288 px input gave only **+0.001 macro F1** (about one photo out of 126), but it also gave the **lowest validation loss** of all runs (0.39 vs 0.50), meaning its probabilities were better calibrated.

### Selected checkpoint

`4_layer34_288`, **epoch 6**, chosen by the rule fixed before training: *highest validation macro F1 across all epochs of all runs (ties: lower validation loss)*. Macro F1 was chosen over accuracy because the classes are unbalanced and both kinds of mistake matter: missing a violation, and wrongly accusing a rider who is wearing a helmet. The checkpoint (`artifacts/best_model.pt`, 42.7 MB) stores the weights **and** the full configuration (`artifacts/config.json`): image size, layers, learning rates, epochs, seed, versions and split sizes.

### Held-out test (evaluated once)

| Metric | Value |
|---|---:|
| **Accuracy** | **82.5%** (52 of 63) |
| **Macro F1** | **0.810** |
| Test loss | 0.445 |

| Class | Precision | Recall | F1 | Photos |
|---|---:|---:|---:|---:|
| no_violation | 0.81 | 0.92 | 0.86 | 38 |
| violation | 0.85 | 0.68 | 0.76 | 25 |

<img src="docs/confusion_matrix.png" alt="Confusion matrix" width="420">

|  | Predicted no_violation | Predicted violation |
|---|---:|---:|
| **Actual no_violation** | 35 | **3 false alarms** |
| **Actual violation** | **8 missed** | 17 |

The test score (82.5%) is close to the validation score (81.7%), so the model was not over-tuned to the validation set. With only 63 test photos, each photo is worth 1.6 percentage points, so the true accuracy could reasonably be several points higher or lower.

**Accuracy by number of riders in the photo (test):**

| Photo has | Photos | Accuracy |
|---|---:|---:|
| 1 rider | 21 | 71.4% |
| 2–3 riders | 23 | 82.6% |
| 4+ riders | 19 | 94.7% |

Single-rider photos are the hardest: one small helmet (or bare head) decides the label. Crowd photos are easier in this dataset because they usually show several bare heads at once.

### Example predictions (sample photos in `sample_images/`, all from the test split)

| Photo | Prediction | Confidence |
|---|---|---:|
| `helmet_scooter.jpg` | ✅ No violation | 97.4% |
| `helmet_two_riders.jpg` | ✅ No violation | 86.6% |
| `helmet_motorbike.jpg` | ✅ No violation | 82.6% |
| `passenger_no_helmet.jpg` | ❌ Violation | 86.8% |
| `no_helmet_motorbike.jpg` | ❌ Violation | 81.3% |
| `no_helmet_night.jpg` | ❌ Violation | 75.6% |

![Correct test predictions](docs/test_correct.png)

### Representative errors

![Test mistakes](docs/test_errors.png)

| Error | What happened | Likely reason |
|---|---|---|
| False alarm, 94% sure | The rider wears a helmet, but **pedestrians behind him do not** | The model sees bare heads anywhere in the photo; it was never taught who is *riding* |
| False alarm, 71% | Crowded scooter, people with **hoods and caps** | Hoods/caps cover the head like a helmet, or hide whether there is one |
| Missed, 96% sure | Three children cycling; the label says **one of them has no helmet**, but that child is small and partly hidden | The bare head is small and half hidden; the two clear helmets dominate |
| Missed, 94% sure | A rider sitting on a motorbike with a **helmet hanging on the bike**, not on her head | A helmet is visible in the photo, so the model says "helmet" |
| Missed, 76% | A cyclist **seen from behind** | The back of the head gives little evidence either way |

The model makes **more missed violations (8) than false alarms (3)**: violation recall is only 0.68.

**A mistake found while testing the app (photo from the internet, not in the dataset and not included in this repo):** a close-up of a man cycling in a city street with **no helmet** was labelled **✅ No violation with 96% confidence**. The most likely reason is **shortcut learning**: in this dataset, most bicycle photos taken in Western city streets show riders **with** helmets, while most bare-headed riders are on motorbikes and scooters in Asian traffic. The model seems to have partly learned *"bicycle in a city street = safe"* from the background and vehicle type, instead of looking only at the rider's head. The same pattern explains the confident missed violations on the test set.

## 8. Metrics explained

- **Accuracy:** share of photos labelled correctly. Easy to read, but misleading when one class is more common.
- **Precision (violation):** when the model says "violation", how often it is right (0.85).
- **Recall (violation):** of all real violations, how many it finds (0.68).
- **F1:** the balance of precision and recall for one class. **Macro F1** averages the F1 of both classes equally, so the smaller class counts as much as the bigger one. This is the metric used to choose the checkpoint.
- **Confusion matrix:** the exact counts of each kind of right and wrong answer.
- **Confidence:** the softmax probability of the predicted class. It is **not** a guarantee: some of the worst mistakes above were made with 94–96% confidence.

## 9. Known failure cases

- **Shortcut learning (vehicle and background):** a bare-headed **cyclist in a city street** can be called "no violation" with high confidence, because most bicycle photos in the training data show helmets. A fix would be to train on head crops (the dataset's boxes) so the model can only look at heads.
- **Who is riding?** The model judges the whole photo. Pedestrians, shop staff or spectators without helmets can trigger a false alarm.
- **Helmet visible but not worn:** a helmet held in the hand, hanging on the mirror or on the seat can hide a violation.
- **Small, distant or hidden heads**, riders seen from behind, motion blur and night photos.
- **Caps, hoods, turbans and scarves** can look like (or hide) a helmet.
- **Out-of-scope photos:** a photo with no riders still gets one of the two answers. The app warns when confidence is below 70%, but a photo of food can still be called "no violation".
- **It cannot point to the rider** without a helmet, because it is a classifier, not an object detector.

## 10. Limitations and responsible use

- **Small dataset:** 629 original photos (440 for training). Results move by several points with a different split, and the test set has only 63 photos.
- **Dataset bias / distribution shift:** the photos are mostly web photos of cyclists and scooter riders in good light. Pakistani traffic (crowded roads, 3–4 people on one bike, CCTV angles, low resolution, dust, night) looks different, so real-world accuracy would likely be **lower**.
- **Mixed vehicle types:** bicycle helmet rules differ from motorbike helmet laws, but the dataset mixes them.
- **Not a decision system:** a violation label could lead to fines or confrontation. With 8 of 25 violations missed and 3 of 38 helmet-wearers wrongly flagged on the test set, it must **never** be used for enforcement, fines or decisions about people. A human must always check.
- **Privacy:** the training photos are public, Public Domain images. Any real deployment would involve photos of identifiable people on public roads and would need consent, legal review and data-protection safeguards. The app does not save uploaded photos.

## 11. Compute requirements

| | |
|---|---|
| Hardware used | Windows laptop, CPU only (no GPU) |
| Disk | ~1.3 GB for the virtual environment (CPU PyTorch + packages), 126 MB dataset zip, 43 MB checkpoint |
| Full training (`python train.py`) | 59 min for all 4 experiments (experiment 4 alone: ~25 min) |
| Smoke run (`--quick`) | ~1–3 min |
| Inference | ~35 ms per photo on CPU (288 px), plus a few seconds to load the model once |
| Optional | A GPU (e.g. Google Colab) makes training several times faster; no code change needed |

## 12. Project structure

```
train.py            data prep + leakage check, baseline, 4 experiments, checkpoint selection, single test evaluation
inference.py        build_model, load_checkpoint (downloads the Release checkpoint if missing), preprocess, predict
app.py              Streamlit app: check a photo, results, how it's built
tests/              14 pytest tests (no dataset, checkpoint or download needed)
sample_images/      6 test-split photos for the app
docs/               committed result charts and metrics shown in this README and the app
MODEL_CARD.md       short model card: intended use, data, metrics, limitations, when not to use
requirements.txt    packages (CPU-only PyTorch)
data/, artifacts/   dataset and training outputs - NOT committed (see .gitignore)
```

## 13. Credits

- Dataset: *Bike Helmet Detection* by Syed Salman Reza, Roboflow Universe, Public Domain.
- Model: ResNet18 (He et al., 2015) with ImageNet weights from torchvision.
- Course: NED AI Bootcamp, Week 4 (Deep Learning), Transfer-learning route.
