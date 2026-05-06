import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score

import matplotlib.pyplot as plt

st.title("Predictive Modeling using Machine Learning")

@st.cache_data
def load_default_data():
    return pd.read_csv("default.csv")

file = st.file_uploader("Upload your CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file)
    st.success("Using uploaded dataset")
else:
    df = load_default_data()
    st.info("Using default dataset")

st.write("Dataset Preview:")
st.dataframe(df)

target = st.selectbox("Select Target Column", df.columns)

if target:
    df = df.dropna(subset=[target])

    X = df.drop(columns=[target])
    y = df[target]

    for col in X.columns:
        X[col] = X[col].astype(str).str.replace(r"[₹,%]", "", regex=True)
        converted = pd.to_numeric(X[col], errors='coerce')

        if converted.notnull().sum() > 0:
            X[col] = converted
            X[col] = X[col].fillna(X[col].mean())
        else:
            X[col] = X[col].fillna("missing")
            X[col] = LabelEncoder().fit_transform(X[col])

    if y.dtype == "object" or y.nunique() < 10:
        problem_type = "classification"
        y = pd.Series(LabelEncoder().fit_transform(y))
    else:
        problem_type = "regression"

    st.write(f"Detected Problem Type: {problem_type.upper()}")

    X = X.apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')

    valid_idx = X.notnull().all(axis=1) & y.notnull()
    X = X[valid_idx]
    y = y[valid_idx]

    if len(X) == 0:
        st.error("No valid data available after cleaning!")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if problem_type == "classification":
            model = RandomForestClassifier()
        else:
            model = RandomForestRegressor()

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        if problem_type == "classification":
            acc = accuracy_score(y_test, y_pred)
            st.write(f"Accuracy: {acc:.2f}")
            cm = confusion_matrix(y_test, y_pred)
            st.write("Confusion Matrix:")
            st.write(cm)
        else:
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            st.write(f"Mean Squared Error: {mse:.2f}")
            st.write(f"R2 Score: {r2:.2f}")

            fig, ax = plt.subplots()
            ax.scatter(y_test, y_pred)
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title("Actual vs Predicted")
            st.pyplot(fig)

if st.checkbox("Show Data Types"):
    st.write(df.dtypes)