# load_data.py — Load and Preprocess Heart Disease Dataset

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess():
    print("Loading Heart Disease Dataset...")

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
               'restecg', 'thalach', 'exang', 'oldpeak',
               'slope', 'ca', 'thal', 'target']

    df = pd.read_csv(url, names=columns, na_values='?')

    # Drop missing values
    df.dropna(inplace=True)

    # Binary classification — 0: no disease, 1: disease
    df['target'] = (df['target'] > 0).astype(int)

    print(f" Dataset loaded! Shape: {df.shape}")
    print(f"   Class distribution:\n{df['target'].value_counts()}")

    #  Features and Target 
    X = df.drop('target', axis=1)
    y = df['target']

    #  Train/Test Split 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    #  Scaling
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X.columns
    )

    print(f"   Train size: {X_train_scaled.shape}, Test size: {X_test_scaled.shape}")
    print(" Preprocessing done!\n")

    return X_train_scaled, X_test_scaled, y_train.reset_index(drop=True), y_test.reset_index(drop=True), X.columns.tolist()


if __name__ == "__main__":
    load_and_preprocess()