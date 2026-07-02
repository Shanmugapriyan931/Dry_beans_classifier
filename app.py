"""
Dry Bean Classifier App
------------------------
Deployable Streamlit app based on Lasso_Practice.ipynb.

The notebook explored both Lasso regression and LogisticRegression on
the Dry Bean dataset (7 bean classes from 16 shape/geometric
features). Lasso is a regression algorithm and doesn't fit a
classification target well here -- fit on the label-encoded classes it
produced R2 ~ 0 with every coefficient at zero (a constant, useless
prediction). This app instead deploys the LogisticRegression model,
which is the one that actually works (~92-93% accuracy) and the one
the notebook's own final cell pickles and predicts with.

Run locally:
    streamlit run app.py

Deploy:
    Push this file + requirements.txt to a repo and deploy on Streamlit
    Community Cloud, or run in a container with:
        streamlit run app.py --server.port $PORT --server.address 0.0.0.0

Faster startup:
    python train_model.py Dry_Bean_Dataset.xlsx
    (creates model.pkl next to this script; app.py loads it automatically)
"""

import io
import os
import pickle

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(page_title="Dry Bean Classifier", layout="wide")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

TARGET_COL = "Class"
FEATURE_COLS = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation",
    "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
    "roundness", "Compactness", "ShapeFactor1", "ShapeFactor2",
    "ShapeFactor3", "ShapeFactor4",
]
REQUIRED_COLS = FEATURE_COLS + [TARGET_COL]

# Sensible default/step values derived from the dataset's descriptive
# stats, used for the manual prediction form.
FEATURE_SPECS = {
    "Area":            {"min": 0.0,  "default": 53048.0, "step": 100.0},
    "Perimeter":       {"min": 0.0,  "default": 855.3,   "step": 1.0},
    "MajorAxisLength": {"min": 0.0,  "default": 320.1,   "step": 1.0},
    "MinorAxisLength": {"min": 0.0,  "default": 202.3,   "step": 1.0},
    "AspectRation":    {"min": 0.0,  "default": 1.58,    "step": 0.01},
    "Eccentricity":    {"min": 0.0,  "default": 0.75,    "step": 0.01},
    "ConvexArea":      {"min": 0.0,  "default": 53768.0, "step": 100.0},
    "EquivDiameter":   {"min": 0.0,  "default": 253.1,   "step": 1.0},
    "Extent":          {"min": 0.0,  "default": 0.75,    "step": 0.01},
    "Solidity":        {"min": 0.0,  "default": 0.987,   "step": 0.001},
    "roundness":       {"min": 0.0,  "default": 0.873,   "step": 0.01},
    "Compactness":     {"min": 0.0,  "default": 0.80,    "step": 0.01},
    "ShapeFactor1":    {"min": 0.0,  "default": 0.0066,  "step": 0.0001},
    "ShapeFactor2":    {"min": 0.0,  "default": 0.0017,  "step": 0.0001},
    "ShapeFactor3":    {"min": 0.0,  "default": 0.64,    "step": 0.01},
    "ShapeFactor4":    {"min": 0.0,  "default": 0.995,   "step": 0.001},
}


@st.cache_resource(show_spinner=False)
def load_pickled_model():
    """Load a pre-trained model.pkl if it exists next to this script."""
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        payload = pickle.load(f)
    return payload["scaler"], payload["model"], payload["label_encoder"], payload["metrics"]


@st.cache_data(show_spinner=False)
def load_and_clean(file_bytes: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv(io.BytesIO(file_bytes))
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded file is missing required columns: {missing}. "
            f"Expected: {REQUIRED_COLS}"
        )
    df = df.dropna()
    return df


@st.cache_resource(show_spinner="Training logistic regression classifier...")
def train_pipeline(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train_encoded)

    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)

    metrics = {
        "train_accuracy": accuracy_score(y_train_encoded, y_pred_train),
        "test_accuracy": accuracy_score(y_test_encoded, y_pred_test),
        "test_report": classification_report(
            y_test_encoded, y_pred_test, target_names=le.classes_, output_dict=True
        ),
    }

    return scaler, model, le, metrics


def build_input_row() -> pd.DataFrame:
    st.subheader("Enter bean measurements")
    cols = st.columns(4)
    values = {}
    for i, (col_name, spec) in enumerate(FEATURE_SPECS.items()):
        target_col = cols[i % 4]
        with target_col:
            values[col_name] = st.number_input(
                col_name, min_value=spec["min"], value=spec["default"],
                step=spec["step"], format="%.4f", key=f"in_{col_name}",
            )
    return pd.DataFrame([values])[FEATURE_COLS]


def main():
    st.title("🫘 Dry Bean Classifier")
    st.caption(
        "Deployed from the Lasso_Practice notebook: LogisticRegression "
        "classifying bean variety from 16 shape/geometric features. "
        "(The notebook's Lasso model doesn't work for this classification "
        "task -- see notes below.)"
    )

    with st.expander("Why LogisticRegression instead of Lasso?"):
        st.write(
            "Lasso is a regression algorithm. Fit on the label-encoded "
            "bean classes, it produced an R2 of essentially 0 and every "
            "coefficient shrank to zero -- meaning it predicted the same "
            "constant value regardless of input. LogisticRegression is "
            "the model actually suited to this classification problem, "
            "achieving ~92-93% accuracy, and is also the model the "
            "original notebook pickles and predicts with in its final cell."
        )

    pretrained = load_pickled_model()
    df = None

    with st.sidebar:
        if pretrained is not None:
            _, _, _, pm = pretrained
            st.success(
                f"Loaded pre-trained model.pkl "
                f"(test accuracy: {pm['test_accuracy']:.3f})"
            )
            st.caption(
                "Using the pickled model - no need to upload data. "
                "Optionally upload the dataset below to retrain live."
            )
        else:
            st.info(
                "No model.pkl found next to app.py. Upload the Dry Bean "
                "dataset below to train live, or run "
                "python train_model.py Dry_Bean_Dataset.xlsx first."
            )

        st.header("Training data (optional if model.pkl exists)")
        st.write(
            "Upload the Dry Bean dataset (.xlsx or .csv), must contain "
            f"columns: {', '.join(REQUIRED_COLS)}."
        )
        uploaded_file = st.file_uploader("Upload file", type=["xlsx", "xls", "csv"])

    if uploaded_file is not None:
        try:
            df = load_and_clean(uploaded_file.getvalue(), uploaded_file.name)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        scaler, model, le, metrics = train_pipeline(df)
    elif pretrained is not None:
        scaler, model, le, metrics = pretrained
    else:
        st.stop()

    tab_predict, tab_metrics, tab_data = st.tabs(
        ["Predict", "Model performance", "Data preview"]
    )

    with tab_metrics:
        col1, col2 = st.columns(2)
        col1.metric("Training accuracy", f"{metrics['train_accuracy']:.3f}" if "train_accuracy" in metrics else "N/A")
        col2.metric("Test accuracy", f"{metrics['test_accuracy']:.3f}")
        if "test_report" in metrics:
            report_df = pd.DataFrame(metrics["test_report"]).T
            st.dataframe(report_df, use_container_width=True)

    with tab_predict:
        input_row = build_input_row()
        if st.button("Predict bean class", type="primary"):
            scaled_input = scaler.transform(input_row)
            pred_encoded = model.predict(scaled_input)[0]
            pred_class = le.inverse_transform([pred_encoded])[0]
            probs = model.predict_proba(scaled_input)[0]
            confidence = probs[pred_encoded]

            st.metric("Predicted bean class", pred_class)
            st.caption(f"Confidence: {confidence:.1%}")

            prob_df = pd.DataFrame({"Class": le.classes_, "Probability": probs}).sort_values(
                "Probability", ascending=False
            )
            st.bar_chart(prob_df.set_index("Class"))

    with tab_data:
        if df is not None:
            st.write(f"Rows after dropna: **{len(df)}**")
            st.dataframe(df, use_container_width=True)
        else:
            st.info(
                "No dataset loaded in this session (using the pickled "
                "model). Upload the dataset in the sidebar to preview data."
            )


if __name__ == "__main__":
    main()
