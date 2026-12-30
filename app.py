"""
Helmet Violation Checker - app.py
=================================
Run (after `python train.py`):
  streamlit run app.py
"""

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import DISPLAY_NAMES, MAX_IMAGE_SIDE, load_checkpoint, predict

ROOT = Path(__file__).resolve().parent
# Results come from artifacts/ after a local training run, or from the committed copies in docs/ (fresh clone without training).
RESULTS = ROOT / "artifacts" if (ROOT / "artifacts" / "metrics.json").exists() else ROOT / "docs"
SAMPLES = sorted((ROOT / "sample_images").glob("*.jpg"))
SAMPLE_LABELS = {
    "helmet_scooter": "🛵 Scooter rider with helmet",
    "helmet_motorbike": "🏍️ Motorbike rider with helmet",
    "helmet_two_riders": "👥 Two riders, both with helmets",
    "no_helmet_motorbike": "🏍️ Motorbike rider without helmet",
    "no_helmet_night": "🌙 Rider without helmet at night",
    "passenger_no_helmet": "👥 Passenger without helmet",
}
# With only 2 answers the top one is always at least 50%, so "unsure" means below 70%.
LOW_CONFIDENCE = 0.70

st.set_page_config(page_title="Helmet Violation Checker", page_icon="🪖", layout="wide")
st.title("🪖 Helmet Violation Checker")
st.write("Give it a photo of bike riders. It tells you if **someone is riding without a helmet**.")

@st.cache_resource
def get_model():
    """Load the saved checkpoint once (downloading it first if needed) and reuse it for every prediction."""
    return load_checkpoint()


try:
    with st.spinner("Loading the model..."):
        model, transform, config = get_model()
except FileNotFoundError:
    st.error("The model isn't trained yet. Run `python train.py` first, then refresh this page.")
    st.stop()
except OSError as error:
    st.error(f"Could not download the model: {error}. Please refresh the page to try again.")
    st.stop()

metrics_path = RESULTS / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

tab_try, tab_results, tab_built = st.tabs(["🔍 Check a photo", "📊 How good is it?", "🛠️ How it's built"])

# ---------------------------------------------------------------- 1. Check a photo
with tab_try:
    source = st.radio("Choose a photo", ["Try an example", "Upload my photo"], horizontal=True)
    image = None
    if source == "Try an example":
        names = [p.stem for p in SAMPLES]
        choice = st.selectbox("Example photo", names, format_func=lambda n: SAMPLE_LABELS.get(n, n))
        image = Image.open(SAMPLES[names.index(choice)])
    else:
        uploaded = st.file_uploader("Upload a photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            try:
                image = Image.open(uploaded)
                image.load()
            except (UnidentifiedImageError, OSError):
                st.error("This file isn't a photo we can open. Please try a JPG or PNG.")
            else:
                if image.width > MAX_IMAGE_SIDE or image.height > MAX_IMAGE_SIDE:
                    st.error("This photo is too big. Please use a smaller one.")
                    image = None

    if image is None:
        st.info("👆 Pick an example or upload a photo.")
    else:
        photo_col, result_col = st.columns([1, 1], gap="large")
        with photo_col:
            st.image(image, width="stretch")
        with result_col:
            started = time.perf_counter()
            best = predict(image, model, transform)[0]
            milliseconds = (time.perf_counter() - started) * 1000
            with st.container(border=True):
                if best["class_name"] == "violation":
                    st.markdown("## ❌ Violation")
                    st.write("Someone is riding **without a helmet**.")
                else:
                    st.markdown("## ✅ No violation")
                    st.write("Everyone is **wearing a helmet**.")
                st.metric("How sure is it?", f"{best['confidence']:.0%}")
                st.progress(best["confidence"])
            if best["confidence"] < LOW_CONFIDENCE:
                st.warning("🤔 **Not sure.** The photo may be blurry, crowded or far away. Please check it yourself.")
            st.caption(f"Checked in {milliseconds:.0f} ms.")

# ---------------------------------------------------------------- 2. How good is it?
with tab_results:
    if metrics is None:
        st.info("Run `python train.py` to see the results.")
    else:
        test = metrics["test"]
        n_test = config["splits"]["test"]["photos"]
        right = round(test["accuracy"] * n_test)
        st.subheader("How good is it?")
        st.write(f"We tested it on **{n_test} new photos** it had never seen.")
        c1, c2, c3 = st.columns(3)
        c1.metric("✅ Got right", f"{right} of {n_test}")
        c2.metric("❌ Missed a violation", test["missed_violations"])
        c3.metric("⚠️ False alarm", test["false_alarms"])
        st.info(f"A simple guess (always saying 'violation') gets **{metrics['baseline']['validation_accuracy']:.0%}** "
                f"right. Our model gets **{test['accuracy']:.1%}**.")

        st.markdown("##### 📈 Technical details")
        with st.expander("Learning curves"):
            st.image(str(RESULTS / "learning_curves.png"))
            st.caption("Dashed = training, solid = validation. If training keeps improving but validation doesn't, "
                       "the model is memorising (overfitting). If both stay low, it's underfitting.")
        with st.expander("Model choice and scores"):
            st.write(f"Chosen: **{config['experiment']}**, epoch {config['best_epoch']}, picked by validation "
                     f"macro F1 ({config['best_validation_macro_f1']:.3f}). The test photos were used once, at the end. "
                     f"Test macro F1: **{test['macro_f1']:.3f}**.")
            experiments = pd.DataFrame([{k: e[k] for k in ("name", "best_epoch", "best_val_macro_f1", "best_val_accuracy",
                                                           "trainable_parameters")} for e in metrics["experiments"]])
            st.dataframe(experiments, hide_index=True, width="stretch")
        with st.expander("Confusion matrix and results for each class"):
            left, right_col = st.columns(2)
            left.image(str(RESULTS / "confusion_matrix.png"))
            per_class = pd.DataFrame(test["per_class"]).T.reset_index(names="class")
            per_class["class"] = per_class["class"].map(DISPLAY_NAMES)
            per_class["support"] = per_class["support"].astype(int)
            right_col.dataframe(per_class, hide_index=True, width="stretch")
        with st.expander("Accuracy by number of riders"):
            st.dataframe(pd.DataFrame(test["accuracy_by_riders"]).T.reset_index(names="photo has"),
                         hide_index=True, width="stretch")
        with st.expander("Mistakes on the test photos"):
            st.image(str(RESULTS / "test_errors.png"))

# ---------------------------------------------------------------- 3. How it's built
with tab_built:
    st.subheader("🛠️ Tech stack")
    st.markdown(
        "- **PyTorch** – the neural network and training\n"
        "- **torchvision** – the pretrained ResNet18 model and image transforms\n"
        "- **scikit-learn** – scores and the confusion matrix\n"
        "- **Matplotlib** – charts\n"
        "- **Streamlit** – this web app\n"
        "- **pytest** – automatic tests"
    )
    st.subheader("🧠 Concepts used")
    st.markdown(
        "- **Transfer learning** – re-use a model already trained on 1.2 million photos\n"
        "- **Frozen vs fine-tuned** – train only the last layer, or also the last block of ResNet18\n"
        "- **One label per photo** – a photo is a violation if any rider has no helmet\n"
        "- **Train / validation / test split** – with a check that no photo is in two splits\n"
        "- **Baseline** – a simple guess to beat\n"
        "- **Data augmentation** – random crops, flips and brightness while training\n"
        "- **Loss & optimizer** – cross-entropy, AdamW\n"
        "- **Learning curves** – underfitting or overfitting?\n"
        "- **Checkpoint** – saving the best epoch\n"
        "- **Confusion matrix, precision, recall, macro F1**"
    )
    st.subheader("📊 Dataset")
    splits = config["splits"]
    st.markdown(
        "- [Bike Helmet Detection](https://universe.roboflow.com/bike-helmets/bike-helmet-detection-2vdjo) by "
        "Syed Salman Reza (Roboflow), version 2, **Public Domain**\n"
        "- Photos of bicycle, scooter and motorbike riders\n"
        f"- {splits['train']['photos']} training · {splits['validation']['photos']} validation · "
        f"{splits['test']['photos']} test photos"
    )
    st.caption("A student project for learning. Not for real enforcement or fines.")
