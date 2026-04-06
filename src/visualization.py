
# visualization.py — All Plots & Charts for the Paper

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_all_plots(df_baseline, importance_dict, X_train, feature_names):
    print(" Generating All Visualizations...")
    print("=" * 50)

    # ── 1. BASELINE ACCURACY COMPARISON BAR CHART ────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df_baseline))
    width = 0.25

    bars1 = ax.bar(x - width, df_baseline['Train Accuracy'], width, 
                   label='Train Accuracy', color='#2196F3', edgecolor='black')
    bars2 = ax.bar(x,         df_baseline['Test Accuracy'],  width, 
                   label='Test Accuracy',  color='#4CAF50', edgecolor='black')
    bars3 = ax.bar(x + width, df_baseline['F1 Score'],       width, 
                   label='F1 Score',       color='#FF5722', edgecolor='black')

    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Baseline Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_baseline['Model'], fontsize=11)
    ax.set_ylim(0.7, 1.05)
    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Add value labels on bars
    for bar in [bars1, bars2, bars3]:
        for rect in bar:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('outputs/plots/baseline_comparison.png', dpi=150)
    plt.show()
    print(" Baseline comparison chart saved!")

    # ── 2. GENERALIZATION GAP BAR CHART ──────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#E53935' if g > 0.05 else '#43A047' for g in df_baseline['Generalization Gap']]
    bars = ax.bar(df_baseline['Model'], df_baseline['Generalization Gap'], 
                  color=colors, edgecolor='black')

    ax.set_title('Generalization Gap Per Model\n(Train Accuracy - Test Accuracy)', 
                 fontsize=13, fontweight='bold')
    ax.set_ylabel('Gap', fontsize=12)
    ax.set_xlabel('Model', fontsize=12)
    ax.axhline(y=0.05, color='orange', linestyle='--', label='Overfit threshold (0.05)')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig('outputs/plots/generalization_gap.png', dpi=150)
    plt.show()
    print(" Generalization gap chart saved!")

    # ── 3. CORRELATION HEATMAP ───────────────────────────────
    plt.figure(figsize=(12, 8))
    corr = X_train.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                mask=mask, linewidths=0.5, square=True)
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/plots/correlation_heatmap.png', dpi=150)
    plt.show()
    print(" Correlation heatmap saved!")

    # ── 4. FEATURE IMPORTANCE HEATMAP (all 3 models) ─────────
    importance_df = pd.DataFrame({
        "Random Forest":       importance_dict["Random Forest"],
        "XGBoost":             importance_dict["XGBoost"],
        "Logistic Regression": importance_dict["Logistic Regression"]
    })

    # Normalize each column to 0-1 for fair comparison
    importance_normalized = importance_df.apply(
        lambda x: (x - x.min()) / (x.max() - x.min())
    )

    plt.figure(figsize=(10, 7))
    sns.heatmap(importance_normalized, annot=True, fmt='.2f',
                cmap='YlOrRd', linewidths=0.5)
    plt.title('Normalized Feature Importance Across Models', 
              fontsize=13, fontweight='bold')
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig('outputs/plots/importance_heatmap.png', dpi=150)
    plt.show()
    print(" Feature importance heatmap saved!\n")

    print(" All visualizations generated successfully!")