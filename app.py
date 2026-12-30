"""
Prediction Studio - app.py
==========================
Run (after `python train.py`):
  streamlit run app.py
"""

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import CHECKPOINT_PATH, CLASS_NAMES, MAX_IMAGE_SIDE, load_checkpoint, predict

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SAMPLES = sorted((ROOT / "sample_images").glob("*.png"))
EMOJI = {
    "airplane": "✈️", "automobile": "🚗", "bird": "🐦", "cat": "🐱", "deer": "🦌",
    "dog": "🐶", "frog": "🐸", "horse": "🐴", "ship": "🚢", "truck": "🚚",
}
LOW_CONFIDENCE = 0.50

st.set_page_config(page_title="Prediction Studio", page_icon="🖼️", layout="wide")
st.title("🖼️ Prediction Studio")
st.write("Show the model a picture and it guesses which of **10 things** it is: "
         + " ".join(f"{EMOJI[c]} {c}" for c in CLASS_NAMES) + ".")

if not CHECKPOINT_PATH.exists():
    st.error("The model hasn't been trained yet. Run `python train.py` first, then refresh this page.")
    st.stop()


@st.cache_resource
def get_model():
    """Load the saved checkpoint once and reuse it for every prediction."""
    return load_checkpoint()


model, transform, config = get_model()
metrics_path = ARTIFACTS / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

tab_try, tab_results, tab_built = st.tabs(["🔍 Try it", "📊 How well it works", "🛠️ How it's built"])

# ---------------------------------------------------------------- 1. Try it
with tab_try:
    source = st.radio("Pick a picture", ["Use a sample picture", "Upload my own"], horizontal=True)
    image = None
    if source == "Use a sample picture":
        names = [p.stem for p in SAMPLES]
        choice = st.selectbox("Sample picture", names, format_func=lambda n: f"{EMOJI.get(n, '')} {n}")
        image = Image.open(SAMPLES[names.index(choice)])
    else:
        uploaded = st.file_uploader("Upload a PNG or JPEG", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            try:
                image = Image.open(uploaded)
                image.load()
            except (UnidentifiedImageError, OSError):
                st.error("That file isn't a readable picture. Please upload a PNG or JPEG.")
            else:
                if image.width > MAX_IMAGE_SIDE or image.height > MAX_IMAGE_SIDE:
                    st.error(f"Please use a picture no larger than {MAX_IMAGE_SIDE} × {MAX_IMAGE_SIDE} pixels.")
                    image = None

    if image is None:
        st.info("Choose a sample picture or upload your own to see a prediction.")
    else:
        picture_col, result_col = st.columns([1, 2], gap="large")
        with picture_col:
            st.image(image, caption=f"{image.width} × {image.height} pixels", width=260)
        with result_col:
            started = time.perf_counter()
            top = predict(image, model, transform, top_k=3)
            milliseconds = (time.perf_counter() - started) * 1000
            best = top[0]
            with st.container(border=True):
                st.markdown(f"### {EMOJI[best['class_name']]} It looks like a **{best['class_name']}**")
                st.metric("Confidence", f"{best['confidence']:.0%}")
                st.progress(best["confidence"])
            if best["confidence"] < LOW_CONFIDENCE:
                st.warning("⚠️ **Low confidence.** The model isn't sure. The picture may be unclear, "
                           "or it may not be one of the 10 things it knows.")
            st.markdown("**Top 3 guesses**")
            for guess in top:
                st.write(f"{EMOJI[guess['class_name']]} {guess['class_name']}: {guess['confidence']:.1%}")
                st.progress(guess["confidence"])
            st.caption(f"Prediction took {milliseconds:.0f} ms on {config['device'].upper()}. "
                       "The model only knows these 10 things, so any picture gets one of them, "
                       "even a photo of a person or food.")

# ---------------------------------------------------------------- 2. Results
with tab_results:
    if metrics is None:
        st.info("Run `python train.py` to create the evaluation results.")
    else:
        test = metrics["test"]
        st.subheader("Final score on 300 test pictures it never saw")
        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline (always one guess)", f"{metrics['baseline']['validation_accuracy']:.0%}")
        m2.metric("Best validation accuracy", f"{config['best_validation_accuracy']:.0%}")
        m3.metric("Held-out test accuracy", f"{test['accuracy']:.0%}")
        st.caption(f"Chosen model: **{config['experiment']}**, epoch {config['best_epoch']}, picked by validation "
                   "accuracy only. The test pictures were used once, at the very end.")

        st.markdown("#### Learning curves")
        st.image(str(ARTIFACTS / "learning_curves.png"))
        st.caption("Dashed = training, solid = validation. If validation keeps improving with training, the model "
                   "is learning useful patterns. If training keeps improving but validation gets worse, it's memorising "
                   "(overfitting).")

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Results for each class")
            per_class = pd.DataFrame(test["per_class"]).T.reset_index(names="class")
            per_class["class"] = per_class["class"].map(lambda c: f"{EMOJI[c]} {c}")
            per_class["support"] = per_class["support"].astype(int)
            st.dataframe(per_class, hide_index=True, width="stretch")
            st.caption("Recall = how many pictures of that class it found. Precision = how often it's right "
                       "when it says that class.")
        with right:
            st.markdown("#### Confusion matrix")
            st.image(str(ARTIFACTS / "confusion_matrix.png"))
            st.caption("Rows = the real class, columns = the model's guess. The diagonal shows correct answers.")

        st.markdown("#### Mistakes it was most sure about")
        st.image(str(ARTIFACTS / "test_errors.png"))
        pairs = ", ".join(f"{p['actual']} → {p['predicted']} ({p['count']})" for p in test["most_confused_pairs"][:4])
        st.caption(f"Most common mix-ups (real → guessed): {pairs}.")

# ---------------------------------------------------------------- 3. How it's built
with tab_built:
    st.subheader("🛠️ Tech stack")
    st.markdown(
        "- **PyTorch** – the neural network and training\n"
        "- **torchvision** – the pretrained ResNet18 model and image transforms\n"
        "- **scikit-learn** – class-wise metrics and the confusion matrix\n"
        "- **Matplotlib** – learning curves and charts\n"
        "- **Streamlit** – this web app\n"
        "- **pytest** – automatic tests"
    )
    st.subheader("🧠 Concepts used")
    st.markdown(
        "- **Transfer learning** – re-use a model already trained on 1.2 million ImageNet photos\n"
        "- **Frozen backbone vs fine-tuning** – train only the new last layer, or also ResNet18's last block\n"
        "- **Train / validation / test split** – learn, choose, then test once\n"
        "- **Baseline** – always guessing one class (10%)\n"
        "- **Data augmentation** – random crops and flips while training\n"
        "- **Loss & optimizer** – cross-entropy loss, AdamW\n"
        "- **Learning curves** – checking for underfitting or overfitting\n"
        "- **Checkpoint** – saving the best epoch by validation accuracy\n"
        "- **Confusion matrix & per-class precision/recall**\n"
        "- **Softmax confidence** – turning scores into probabilities"
    )
    st.subheader("📊 Dataset")
    st.markdown(
        "- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009): tiny 32×32 colour photos "
        "in 10 classes\n"
        "- This project uses the **balanced classroom subset** from the course (1,500 pictures)\n"
        f"- Split: {config['split_sizes']['train']} train · {config['split_sizes']['validation']} validation · "
        f"{config['split_sizes']['test']} test"
    )
    st.caption("Student project for learning. Not for real decisions.")
