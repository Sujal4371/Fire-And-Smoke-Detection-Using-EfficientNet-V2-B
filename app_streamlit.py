import json
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf
from pathlib import Path

# ------------------ CONFIG ------------------ #
BASE_DIR = Path(__file__).resolve().parent

# Preferred filenames (your Fire_Smoke2.py outputs)
DEFAULT_MODEL = BASE_DIR / "fire_smoke_detection_model.h5"
DEFAULT_CLASSES = BASE_DIR / "class_indices.json"

# Backward/alternate filenames (if you used these earlier)
ALT_MODEL = BASE_DIR / "efficientnet_fire_smoke.h5"
ALT_CLASSES = BASE_DIR / "class_indices_efficientnet.json"

IMG_SIZE = (224, 224)

st.set_page_config(page_title="Fire / Smoke Detector", page_icon="🔥", layout="centered")

# ------------------ SIDEBAR ------------------ #
st.sidebar.title("🔥 Fire / Smoke Detector")
st.sidebar.markdown(
    """
This tool uses a **deep learning model (EfficientNetV2-based CNN)**  
to classify an image into:

- 🔥 **Fire**  
- 💨 **Smoke**  
- 🌿 **Normal**
"""
)

confidence_threshold = st.sidebar.slider(
    "Confidence threshold for *high* certainty",
    min_value=0.5,
    max_value=0.99,
    value=0.75,
    step=0.01,
)

detailed_view = st.sidebar.checkbox("Show detailed view (tables & explanations)", value=True)

with st.sidebar.expander("ℹ️ How it works"):
    st.markdown(
        """
1. The image is resized to **224×224** and normalized.  
2. It is passed through a trained CNN model.  
3. The model outputs a probability for each class.  
4. The class with the highest probability is chosen as the prediction.
"""
    )

# ------------------ PATH RESOLUTION ------------------ #
def resolve_paths():
    """
    Prefer the Fire_Smoke2.py outputs:
      - fire_smoke_detection_model.h5
      - class_indices.json
    Fall back to alternate filenames if those exist.
    """
    if DEFAULT_MODEL.exists() and DEFAULT_CLASSES.exists():
        return DEFAULT_MODEL, DEFAULT_CLASSES

    if ALT_MODEL.exists() and ALT_CLASSES.exists():
        return ALT_MODEL, ALT_CLASSES

    # If one exists but not the other, show a helpful error
    existing = [p.name for p in [DEFAULT_MODEL, DEFAULT_CLASSES, ALT_MODEL, ALT_CLASSES] if p.exists()]
    raise FileNotFoundError(
        "Could not find model + class mapping files.\n\n"
        f"Looked for:\n- {DEFAULT_MODEL.name} + {DEFAULT_CLASSES.name}\n"
        f"- {ALT_MODEL.name} + {ALT_CLASSES.name}\n\n"
        f"Files present in app folder: {existing}\n\n"
        "Fix: Put the .h5 and .json in the SAME folder as this Streamlit file, "
        "or rename them to match."
    )

MODEL_PATH, CLASS_INDICES_PATH = resolve_paths()

# ------------------ MODEL LOADING ------------------ #
@st.cache_resource
def load_model_and_labels(model_path: Path, classes_path: Path):
    # compile=False avoids errors with some h5 saves
    model = tf.keras.models.load_model(str(model_path), compile=False)

    with open(classes_path, "r") as f:
        class_map = json.load(f)

    # class_indices.json is like {"Fire":0,"Smoke":1,"Normal":2}
    idx_to_class = {int(v): k for k, v in class_map.items()}
    return model, idx_to_class

def preprocess(img: Image.Image):
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(model, idx_to_class, img: Image.Image):
    x = preprocess(img)
    preds = model.predict(x, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    top_label = idx_to_class.get(top_idx, "Unknown")
    conf = float(preds[top_idx])
    per_class = {idx_to_class[i]: float(preds[i]) for i in range(len(preds)) if i in idx_to_class}
    return top_label, conf, per_class

def interpret_confidence(conf, threshold):
    if conf >= threshold:
        return "High", "✅ The model is highly confident in this prediction."
    elif conf >= 0.5:
        return "Medium", "⚠️ The model is moderately confident. Consider verifying."
    else:
        return "Low", "❗ Confidence is low. Treat this result with caution."

# ------------------ SESSION STATE ------------------ #
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_file" not in st.session_state:
    st.session_state.last_file = None

# ------------------ MAIN UI ------------------ #
st.title("🔥 Fire / Smoke Detection")
st.caption("Upload an image to check whether it shows **Fire**, **Smoke**, or **Normal**.")

# Load model once
try:
    model, idx_to_class = load_model_and_labels(MODEL_PATH, CLASS_INDICES_PATH)
except Exception as e:
    st.error(f"❌ Model could not be loaded:\n\n{e}")
    st.stop()

uploaded = st.file_uploader(
    "Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=False
)

# Clear button (clears state)
colA, colB = st.columns([1, 3])
with colA:
    if st.button("🔁 Clear"):
        st.session_state.last_result = None
        st.session_state.last_file = None
        st.rerun()

if uploaded:
    img = Image.open(uploaded)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.image(img, caption="Uploaded Image", use_container_width=True)
    with col2:
        st.markdown("**Image details**")
        st.write(f"• Filename: `{uploaded.name}`")
        st.write(f"• Format: `{img.format}`")
        st.write(f"• Size: `{img.size[0]} × {img.size[1]}`")

    predict_btn = st.button("🔍 Predict")

    if predict_btn:
        with st.spinner("Analyzing image with the model..."):
            label, conf, per_class = predict(model, idx_to_class, img)
        st.session_state.last_result = (label, conf, per_class)
        st.session_state.last_file = uploaded.name

    if st.session_state.last_result is not None:
        label, conf, per_class = st.session_state.last_result
        conf_level, conf_msg = interpret_confidence(conf, confidence_threshold)

        st.markdown("---")
        st.subheader("🔎 Prediction Summary")

        st.markdown(
            f"""
**Predicted Class:** `{label}`  
**Confidence:** `{conf:.2f}`  
**Confidence Level:** **{conf_level}**

{conf_msg}
"""
        )

        if detailed_view:
            st.markdown("---")
            st.subheader("📊 Class-wise Probabilities")

            df = (
                pd.DataFrame(
                    [{"Class": k, "Probability": v, "Percentage": round(v * 100, 2)} for k, v in per_class.items()]
                )
                .sort_values("Probability", ascending=False)
                .reset_index(drop=True)
            )

            col_table, col_chart = st.columns([1, 2])

            with col_table:
                st.markdown("**Prediction Table**")
                st.dataframe(
                    df.style.format({"Probability": "{:.3f}", "Percentage": "{:.2f}%"}),
                    use_container_width=True,
                )

            with col_chart:
                st.markdown("**Probability Bar Chart**")
                chart_df = df.set_index("Class")[["Percentage"]]
                st.bar_chart(chart_df)

            with st.expander("🧠 What do these numbers mean?"):
                st.markdown(
                    """
- Each **percentage** shows how likely the model thinks the image belongs to that class.  
- The **highest** percentage becomes the prediction.  
- A **large gap** means higher certainty; close probabilities mean ambiguity.
"""
                )
else:
    st.info("👆 Upload an image above to begin.")
