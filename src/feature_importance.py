# feature_importance.py — Rank Features & SHAP Analysis

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

def analyze_feature_importance(models, X_train, X_test, feature_names):
    print(" Analyzing Feature Importance...")
    print("=" * 50)

    importance_dict = {}

    # ── 1. RANDOM FOREST IMPORTANCE ──────────────────────────
    rf_model = models["Random Forest"]
    rf_importance = pd.Series(
        rf_model.feature_importances_,
        index=feature_names
    ).sort_values(ascending=False)

    importance_dict["Random Forest"] = rf_importance
    print("\n Random Forest Feature Importance:")
    print(rf_importance)

    # ── 2. XGBOOST IMPORTANCE ────────────────────────────────
    xgb_model = models["XGBoost"]
    xgb_importance = pd.Series(
        xgb_model.feature_importances_,
        index=feature_names
    ).sort_values(ascending=False)

    importance_dict["XGBoost"] = xgb_importance
    print("\n XGBoost Feature Importance:")
    print(xgb_importance)

    # ── 3. LOGISTIC REGRESSION IMPORTANCE ────────────────────
    lr_model = models["Logistic Regression"]
    lr_importance = pd.Series(
        np.abs(lr_model.coef_[0]),
        index=feature_names
    ).sort_values(ascending=False)

    importance_dict["Logistic Regression"] = lr_importance
    print("\n Logistic Regression Feature Importance (|coef|):")
    print(lr_importance)

    # ── 4. PLOT IMPORTANCE CHARTS ────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    colors = ['#2196F3', '#4CAF50', '#FF5722']

    for ax, (name, importance), color in zip(axes, importance_dict.items(), colors):
        importance.plot(kind='barh', ax=ax, color=color)
        ax.set_title(f'{name}\nFeature Importance', fontsize=12, fontweight='bold')
        ax.set_xlabel('Importance Score')
        ax.invert_yaxis()

    plt.suptitle('Feature Importance Across All Models', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/plots/feature_importance.png', dpi=150)
    plt.show()
    print("\n Feature importance plot saved!")

    # 5. SHAP ANALYSIS (Random Forest)
    print("\n Running SHAP Analysis on Random Forest...")
    explainer   = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values[:, :, 1] if shap_values.ndim == 3 else shap_values,
        X_test,
        feature_names=feature_names,
        show=False
    )
    plt.title('SHAP Summary Plot — Random Forest', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/plots/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(" SHAP summary plot saved!\n")

    # 6. SAVE IMPORTANCE RANKINGS 
    importance_df = pd.DataFrame({
        "Random Forest":       rf_importance,
        "XGBoost":             xgb_importance,
        "Logistic Regression": lr_importance
    })
    importance_df.to_csv("outputs/results/feature_importance_rankings.csv")
    print(" Feature importance rankings saved!\n")

    return importance_dict