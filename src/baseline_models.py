# baseline_models.py — Train 3 Models & Record Accuracy

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier

def train_baseline_models(X_train, X_test, y_train, y_test):
    print(" Training Baseline Models...")
    print("=" * 50)

    models = {
        "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost":              XGBClassifier(n_estimators=100, random_state=42, verbosity=0),
        "Logistic Regression":  LogisticRegression(max_iter=1000, random_state=42)
    }

    results = []

    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)

        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred  = model.predict(X_test)

        # Scores
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc  = accuracy_score(y_test,  y_test_pred)
        f1        = f1_score(y_test, y_test_pred)
        gap       = train_acc - test_acc  # generalization gap

        results.append({
            "Model":            name,
            "Train Accuracy":   round(train_acc, 4),
            "Test Accuracy":    round(test_acc,  4),
            "F1 Score":         round(f1,        4),
            "Generalization Gap": round(gap,     4)
        })

        print(f"\n {name}")
        print(f"   Train Accuracy : {train_acc:.4f}")
        print(f"   Test Accuracy  : {test_acc:.4f}")
        print(f"   F1 Score       : {f1:.4f}")
        print(f"   Gap (overfit)  : {gap:.4f}")
        print(f"\n{classification_report(y_test, y_test_pred)}")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/results/baseline_results.csv", index=False)
    print(" Baseline results saved to outputs/results/baseline_results.csv\n")

    return models, results_df


if __name__ == "__main__":
    from load_data import load_and_preprocess
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess()
    train_baseline_models(X_train, X_test, y_train, y_test)