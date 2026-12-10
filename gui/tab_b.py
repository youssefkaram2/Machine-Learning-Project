from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from skimage.color import rgb2hsv
from skimage.feature import hog
from sklearn.preprocessing import normalize


MODELS = Path(__file__).resolve().parent.parent / "models"


@st.cache_resource
def load_part_b():
    logreg = joblib.load(MODELS / "part_b_logreg.joblib")
    knn = joblib.load(MODELS / "part_b_knn.joblib")
    kmeans = joblib.load(MODELS / "part_b_kmeans.joblib")
    ensemble = joblib.load(MODELS / "part_b_ensemble.joblib")
    return logreg, knn, kmeans, ensemble


def preprocess_image(original, img_size):

    img = original.convert("RGB")
    img = ImageOps.fit(img, (img_size, img_size), Image.Resampling.LANCZOS)
    return img, np.array(img, dtype=np.float32) / 255.0


def hog_features(img01, cell):
    return hog(img01, orientations=9, pixels_per_cell=(cell, cell),
               cells_per_block=(2, 2), channel_axis=-1).reshape(1, -1)


def color_features(img01, bins=(12, 4, 4)):
    hsv = rgb2hsv(img01).reshape(-1, 3)
    h, _ = np.histogramdd(hsv, bins=bins, range=[(0, 1)] * 3)
    h = h.ravel()
    return np.sqrt(h / h.sum()).reshape(1, -1)


def fuse(color, hog_feat, w_hog):

    return np.hstack([normalize(color), w_hog * normalize(hog_feat)])


def make_features(img01, bundle):

    name = bundle["feature_name"]
    if name == "Raw":
        x = img01.reshape(1, -1)
    elif name == "HOG-8":
        x = hog_features(img01, 8)
    elif name == "HOG-16":
        x = hog_features(img01, 16)
    elif name == "Color":
        x = color_features(img01)
    elif name == "PCA":
        x = bundle["pca"].transform(img01.reshape(1, -1))
    else:
        x = fuse(color_features(img01), hog_features(img01, 16), bundle["w_hog"])

    if bundle["scaler"] is not None:
        x = bundle["scaler"].transform(x)
    return x


def show_tab_b():
    logreg, knn, kmeans, ensemble = load_part_b()

    st.subheader("Flower image classification")
    st.write("Upload a flower photo. The saved models are loaded, not retrained.")
    st.caption("Classes: " + ", ".join(logreg["classes"]))

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    original = Image.open(uploaded)
    small, img01 = preprocess_image(original, logreg["img_size"])

    pic1, pic2 = st.columns(2)
    pic1.image(original, caption="Uploaded image", width=300)
    pic2.image(small.resize((256, 256), Image.Resampling.NEAREST),
               caption="What the models see (64 x 64)", width=300)

    x_lr = make_features(img01, logreg)
    x_knn = make_features(img01, knn)
    x_km = make_features(img01, kmeans)

    lr_label = logreg["model"].predict(x_lr)[0]
    lr_proba = logreg["model"].predict_proba(x_lr)[0]
    knn_label = knn["model"].predict(x_knn)[0]
    knn_proba = knn["model"].predict_proba(x_knn)[0]
    cluster = int(kmeans["model"].predict(x_km)[0])
    km_label = kmeans["mapping"][cluster]


    ens_classes = np.array(ensemble["classes"])
    ens_proba = ensemble["lr_weight"] * lr_proba + ensemble["knn_weight"] * knn_proba
    ens_label = ens_classes[np.argmax(ens_proba)]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Logistic Regression", str(lr_label).upper())
    col1.caption("Features: " + logreg["feature_name"])
    col1.bar_chart(pd.DataFrame({"probability": lr_proba}, index=logreg["model"].classes_))

    col2.metric("KNN", str(knn_label).upper())
    col2.caption("Features: " + knn["feature_name"])
    col2.bar_chart(pd.DataFrame({"probability": knn_proba}, index=knn["model"].classes_))

    col3.metric("Ensemble (Bonus)", str(ens_label).upper())
    col3.caption("Soft voting: " + str(ensemble["lr_weight"]) + " x Logistic Regression + "
                 + str(ensemble["knn_weight"]) + " x KNN")
    col3.bar_chart(pd.DataFrame({"probability": ens_proba}, index=ens_classes))

    col4.metric("K-Means", str(km_label).upper())
    col4.caption("Features: " + kmeans["feature_name"]
                 + ". Cluster " + str(cluster) + " is mapped to " + str(km_label)
                 + ". K-Means is unsupervised, so it is the weakest model here.")