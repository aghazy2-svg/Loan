import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_PATH = Path(__file__).resolve().parent / "loan.csv"
MODEL_PATH = Path(__file__).resolve().parent / "loan_model.joblib"
NN_MODEL_PATH = Path(__file__).resolve().parent / "nn_model.h5"
REPORT_PATH = Path(__file__).resolve().parent / "classification_report.txt"


def build_features():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Loan Approved"]).copy()
    y = df["Loan Approved"].astype(int)

    X["Total Income"] = X["Applicant Income($)"] + X["Coapplicant Income($)"]
    X["Income_to_Loan"] = X["Applicant Income($)"] / (X["Loan Amount($000)"] + 1e-6)
    X["Credit_Score_Weighted"] = X["Credit Score"] * X["Credit History"]
    X["Property_Score"] = X["Credit Score"] + (X["Credit History"] * 100)
    X["Loan_Stress"] = X["Loan Amount($000)"] / (X["Applicant Income($)"] + 1e-6)
    X["Income_Quality"] = X["Applicant Income($)"] / (X["Credit Score"] + 1e-6)

    return X, y


def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    X, y = build_features()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    nn = build_model(X_train_t.shape[1])
    nn.fit(X_train_t, y_train, epochs=80, batch_size=32, verbose=0)

    nn_prob = nn.predict(X_test_t, verbose=0).ravel()
    gb = GradientBoostingClassifier(random_state=42, n_estimators=300, learning_rate=0.05)
    gb.fit(X_train_t, y_train)
    gb_prob = gb.predict_proba(X_test_t)[:, 1]

    blended_prob = 0.6 * nn_prob + 0.4 * gb_prob
    preds = (blended_prob >= 0.5).astype(int)
    accuracy = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, target_names=["Rejected", "Approved"])

    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        handle.write(f"Accuracy: {accuracy:.4f}\n\n")
        handle.write(report)

    # Save TensorFlow model separately (cloud-friendly format)
    nn.save(str(NN_MODEL_PATH))

    # Save preprocessor and meta_model with joblib (without the NN model)
    artifact = {
        "preprocessor": preprocessor,
        "meta_model": gb,
        "feature_columns": X.columns.tolist(),
    }
    joblib.dump(artifact, MODEL_PATH)

    print(f"Accuracy: {accuracy:.4f}")
    print(report)


if __name__ == "__main__":
    main()
