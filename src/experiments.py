# ============================================================
# experiments.py — Core Feature Removal Experiment
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

def run_experiments(X_train, X_test, y_train, y_test, importance_dict, feature_names):
    print(" Running Core Feature Removal Experiment...")
    print("=" * 50)

    # ── 1. BUILD CONSENSUS FEATURE RANKING ───────────────────
    # Normalize each model's importance to 0-1
    rankings = pd.DataFrame()
    for model_name, importance in importance_dict.items():
        normalized = (importance - importance.min()) / (importance.max() - importance.min())
        rankings[model_name] = normalized

    # Average rank across all models
    rankings['consensus'] = rankings.mean(axis=1)
    consensus_ranking = rankings['consensus'].sort_values(ascending=False)

    print("\n Consensus Feature Ranking (most to least dominant):")
    for i, (feat, score) in enumerate(consensus_ranking.items()):
        print(f"   {i+1}. {feat:12s} — {score:.4f}")

    # Features to remove in order
    features_to_remove = consensus_ranking.index.tolist()

    # ── 2. DEFINE MODELS ─────────────────────────────────────
    def get_models():
        return {
            "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
            "XGBoost":             XGBClassifier(n_estimators=100, random_state=42, verbosity=0),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
        }

    # ── 3. RUN EXPERIMENT ────────────────────────────────────
    all_results = []
    max_removals = 8

    for n_remove in range(0, max_removals + 1):
        if n_remove == 0:
            removed = []
            current_features = feature_names.copy()
        else:
            removed = features_to_remove[:n_remove]
            current_features = [f for f in feature_names if f not in removed]

        if len(current_features) < 3:
            break

        X_train_exp = X_train[current_features]
        X_test_exp  = X_test[current_features]

        print(f"\n Round {n_remove} — Removed: {removed if removed else 'None (Baseline)'}")
        print(f"   Features remaining: {len(current_features)} → {current_features}")

        models = get_models()
        for model_name, model in models.items():
            model.fit(X_train_exp, y_train)

            train_acc = accuracy_score(y_train, model.predict(X_train_exp))
            test_acc  = accuracy_score(y_test,  model.predict(X_test_exp))
            f1        = f1_score(y_test, model.predict(X_test_exp))
            gap       = train_acc - test_acc

            all_results.append({
                "Round":            n_remove,
                "Features Removed": n_remove,
                "Removed Features": str(removed),
                "Features Left":    len(current_features),
                "Model":            model_name,
                "Train Accuracy":   round(train_acc, 4),
                "Test Accuracy":    round(test_acc,  4),
                "F1 Score":         round(f1,        4),
                "Generalization Gap": round(gap,     4)
            })

            print(f"   {model_name:22s} → Train: {train_acc:.4f} | Test: {test_acc:.4f} | Gap: {gap:.4f}")

    # ── 4. SAVE RESULTS ──────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    results_df.to_csv("outputs/results/experiment_results.csv", index=False)
    print("\n Experiment results saved!")

    # ── 5. PLOT ACCURACY CURVES ──────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    model_names  = ["Random Forest", "XGBoost", "Logistic Regression"]
    colors_train = ["#1565C0", "#2E7D32", "#6A1B9A"]
    colors_test  = ["#42A5F5", "#66BB6A", "#AB47BC"]

    for ax, model_name, ct, cv in zip(axes, model_names, colors_train, colors_test):
        model_data = results_df[results_df["Model"] == model_name]

        ax.plot(model_data["Features Removed"], model_data["Train Accuracy"],
                marker='o', color=ct, linewidth=2.5, label="Train Accuracy", linestyle='--')
        ax.plot(model_data["Features Removed"], model_data["Test Accuracy"],
                marker='s', color=cv, linewidth=2.5, label="Test Accuracy", linestyle='-')

        # Mark the peak test accuracy
        peak_idx  = model_data["Test Accuracy"].idxmax()
        peak_x    = model_data.loc[peak_idx, "Features Removed"]
        peak_y    = model_data.loc[peak_idx, "Test Accuracy"]
        ax.annotate(f'Peak\n{peak_y:.3f}',
                    xy=(peak_x, peak_y),
                    xytext=(peak_x + 0.3, peak_y + 0.01),
                    fontsize=9, color='red',
                    arrowprops=dict(arrowstyle='->', color='red'))

        ax.set_title(f'{model_name}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Number of Top Features Removed', fontsize=11)
        ax.set_ylabel('Accuracy', fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_ylim(0.6, 1.05)

    plt.suptitle('Effect of Removing Dominant Features on Model Accuracy',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/plots/accuracy_curves.png', dpi=150)
    plt.show()
    print(" Accuracy curves saved!")

    # ── 6. PLOT GENERALIZATION GAP CURVES ────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    gap_colors = ["#1565C0", "#2E7D32", "#6A1B9A"]

    for model_name, color in zip(model_names, gap_colors):
        model_data = results_df[results_df["Model"] == model_name]
        ax.plot(model_data["Features Removed"], model_data["Generalization Gap"],
                marker='o', color=color, linewidth=2.5, label=model_name)

    ax.axhline(y=0.05, color='orange', linestyle='--', linewidth=1.5, label='Overfit Threshold (0.05)')
    ax.set_title('Generalization Gap vs Features Removed', fontsize=14, fontweight='bold')
    ax.set_xlabel('Number of Top Features Removed', fontsize=12)
    ax.set_ylabel('Generalization Gap (Train - Test)', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('outputs/plots/generalization_gap_curve.png', dpi=150)
    plt.show()
    print(" Generalization gap curve saved!")

    # ── 7. SUMMARY TABLE ─────────────────────────────────────
    print("\n EXPERIMENT SUMMARY — Best Test Accuracy Per Model:")
    print("=" * 60)
    for model_name in model_names:
        model_data   = results_df[results_df["Model"] == model_name]
        baseline     = model_data[model_data["Features Removed"] == 0]["Test Accuracy"].values[0]
        best_row     = model_data.loc[model_data["Test Accuracy"].idxmax()]
        improvement  = best_row["Test Accuracy"] - baseline
        print(f"\n  {model_name}")
        print(f"  Baseline Test Accuracy  : {baseline:.4f}")
        print(f"  Best Test Accuracy      : {best_row['Test Accuracy']:.4f}")
        print(f"  Features Removed        : {int(best_row['Features Removed'])}")
        print(f"  Improvement             : +{improvement:.4f} ({improvement*100:.2f}%)")

    print("\n Core experiment complete!\n")
    return results_df