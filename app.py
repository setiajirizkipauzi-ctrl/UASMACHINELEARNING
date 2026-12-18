import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

st.set_page_config(page_title="Credit Card Customer ML", layout="wide")
st.title("💳 Credit Card Customer Data Analysis & Prediction")
st.write("Aplikasi web Streamlit sederhana: EDA → Preprocessing → PCA + Logistic Regression → Evaluasi Metrik.")

# Load Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("CC GENERAL.csv")
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("File `CC GENERAL.csv` tidak ditemukan! Pastikan berada di satu folder dengan `app.py`.")
    st.stop()

# Sidebar navigasi
menu = st.sidebar.radio(
    "Navigasi",
    ["1. Overview & EDA", "2. Preprocessing & Modeling", "3. Prediksi Interaktif"]
)

# Preprocessing dasar untuk pipeline
def prepare_data(data):
    d = data.copy()
    if "CUST_ID" in d.columns:
        d = d.drop(columns=["CUST_ID"])
    # Isi missing value dengan median
    d = d.fillna(d.median(numeric_only=True))
    # Target biner contoh (bisa disesuaikan dengan target di notebook kamu)
    # Misal: High Balance (1 jika BALANCE > median, 0 jika <= median)
    median_bal = d["BALANCE"].median()
    d["TARGET"] = (d["BALANCE"] > median_bal).astype(int)
    X = d.drop(columns=["BALANCE", "TARGET"])
    y = d["TARGET"]
    return d, X, y

df_clean, X, y = prepare_data(df)

# Train pipeline PCA + Logistic Regression
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    return pipe, X_train, X_test, y_train, y_test, y_pred

pipe, X_train, X_test, y_train, y_test, y_pred = train_model(X, y)

# --- MENU 1: EDA ---
if menu == "1. Overview & EDA":
    st.header("Exploratory Data Analysis (EDA)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Baris", df.shape[0])
    col2.metric("Jumlah Kolom", df.shape[1])
    col3.metric("Total Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Preview Data")
    st.dataframe(df.head(10))

    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe().T)

    st.subheader("Missing Values per Kolom")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        st.bar_chart(missing)
    else:
        st.success("Tidak ada missing values.")

    st.subheader("Distribusi Fitur Numerik")
    num_cols = df_clean.drop(columns=["TARGET"]).columns.tolist()
    selected_col = st.selectbox("Pilih kolom untuk melihat distribusi:", num_cols)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df_clean[selected_col], kde=True, ax=ax, color="steelblue")
    ax.set_title(f"Distribusi {selected_col}")
    st.pyplot(fig)

    st.subheader("Heatmap Korelasi")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_clean.drop(columns=["TARGET"]).corr(), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# --- MENU 2: MODELING & METRIK ---
elif menu == "2. Preprocessing & Modeling":
    st.header("Pipeline: StandardScaler + PCA + Logistic Regression")
    st.write(f"Jumlah komponen PCA (95% variance): **{pipe.named_steps['pca'].n_components_}** fitur.")

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc:.4f}")
    c2.metric("Precision", f"{prec:.4f}")
    c3.metric("Recall", f"{rec:.4f}")
    c4.metric("F1-Score", f"{f1:.4f}")

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

# --- MENU 3: PREDIKSI INTERAKTIF ---
elif menu == "3. Prediksi Interaktif":
    st.header("Simulasi Prediksi Kategori Saldo Nasabah")
    st.write("Masukkan nilai fitur di bawah ini (default menggunakan nilai median dataset):")

    input_data = {}
    cols = st.columns(3)
    for idx, col in enumerate(X.columns):
        default_val = float(X[col].median())
        with cols[idx % 3]:
            input_data[col] = st.number_input(col, value=default_val)

    if st.button("Prediksi"):
        input_df = pd.DataFrame([input_data])
        pred = pipe.predict(input_df)[0]
        proba = pipe.predict_proba(input_df)[0][pred]
        label = "High Balance (Di atas Median)" if pred == 1 else "Low Balance (Di bawah/sama dengan Median)"
        st.success(f"Hasil Prediksi: **{label}** (Confidence: **{proba*100:.2f}%**)")