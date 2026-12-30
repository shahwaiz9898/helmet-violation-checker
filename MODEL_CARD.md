# Model Card: Helmet Violation Checker v1

Full details, charts and examples are in [README.md](README.md). This card is the short summary.

## Intended use
A classroom demonstration of transfer learning for image classification: given a photo of bike/scooter riders, say whether **at least one rider has no helmet**. For learning about data splits, baselines, fine-tuning, evaluation and inference. **Not for real enforcement, fines or any decision about a person.**

## Dataset and licence
- **Dataset:** *Bike Helmet Detection* v2 by Syed Salman Reza, [Roboflow Universe](https://universe.roboflow.com/bike-helmets/bike-helmet-detection-2vdjo), Pascal VOC export.
- **Licence:** Public Domain.
- **Labels:** boxes `With Helmet` / `Without Helmet` turned into one label per photo: `violation` (1) if any box is `Without Helmet`, else `no_violation` (0).
- **Split (dataset's own, per original photo):** train 3,417 photos (440 originals + Roboflow augmented copies), validation 126, test 63. Leakage check by original-photo name and pixels: no overlap.
- **Coverage gaps:** mostly web photos of cyclists and scooter riders in good light; few low-resolution, CCTV-style, night or South Asian traffic scenes.

## Model architecture
- **Backbone:** ResNet18, ImageNet weights (`ResNet18_Weights.IMAGENET1K_V1`).
- **Head:** new `Linear(512, 2)`.
- **Trained layers:** head + `layer3` + `layer4` (10.5 M parameters); earlier layers frozen.
- **Loss / optimizer:** cross-entropy with label smoothing 0.1; AdamW, learning rate 1e-3 (head) and 1e-4 (backbone), cosine schedule, batch size 16, 8 epochs.

## Baseline and evaluation
| | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline: always "violation" (validation) | 42.1% | 0.296 |
| Selected model, best epoch 6 (validation) | 81.7% | 0.802 |
| **Selected model (held-out test, used once)** | **82.5%** | **0.810** |

- **Per class (test):** no_violation precision 0.81 / recall 0.92; violation precision 0.85 / recall 0.68.
- **Confusion matrix (test):** 35 correct OK, 17 correct violations, **3 false alarms, 8 missed violations**.
- **Selection:** best validation macro F1 over all epochs of 4 experiments (frozen; + layer4; + layer3 & schedule; + 288 px input).
- **Representative errors:** bare-headed pedestrians causing false alarms; a helmet hanging on the bike hiding a violation; small or partly hidden heads; riders seen from behind; a bare-headed cyclist in a city street called "no violation" with 96% confidence (shortcut learning: most bicycle photos in the data show helmets).

## Input preprocessing
- **Accepted files:** JPG, PNG (up to 4096 × 4096).
- **Colour:** converted to RGB (greyscale/transparent images included).
- **Resize:** whole photo to 288 × 288, no crop.
- **Tensor:** float32, shape `[1, 3, 288, 288]`.
- **Normalisation:** ImageNet mean/std.
- **Matching training:** `inference.py` rebuilds the evaluation transform from the image size stored in the checkpoint config.

## Compute and reproducibility
Python 3.14, PyTorch 2.16.0 (CPU), torchvision 0.29.2, seed 42, CPU laptop, 59 min for all experiments. Checkpoint + config: `artifacts/best_model.pt` (also attached to the GitHub Release for the app).

## Limitations and risks
Small dataset (63 test photos, so roughly ±10 points of uncertainty); misses about 1 in 3 violations on the test set; overconfident mistakes (up to 96%); likely lower accuracy on Pakistani traffic and CCTV images (distribution shift); judges the whole photo, so it cannot tell riders from pedestrians or point to the rider at fault; mixes bicycle and motorbike helmet rules. Photos of identifiable people raise privacy issues in any real use.

## When not to use this model
Never for issuing fines, police action, insurance, employment or any decision that affects a person. Confidence is not a guarantee of correctness. A human must always check.
