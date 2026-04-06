# ============================================================
# main.py — Run Everything in Order
# ============================================================
import matplotlib
matplotlib.use('Agg')
from src.load_data import load_and_preprocess
from src.baseline_models import train_baseline_models
from src.feature_importance import analyze_feature_importance
from src.visualization import generate_all_plots
from src.experiments import run_experiments

# Step 1 — Load and preprocess data
X_train, X_test, y_train, y_test, feature_names = load_and_preprocess()

# Step 2 — Train baseline models
models, baseline_results = train_baseline_models(X_train, X_test, y_train, y_test)

# Step 3 — Analyze feature importance
importance_dict = analyze_feature_importance(models, X_train, X_test, feature_names)

# Step 4 — Generate all visualizations
generate_all_plots(baseline_results, importance_dict, X_train, feature_names)

# Step 5 — Run core experiment
experiment_results = run_experiments(X_train, X_test, y_train, y_test, importance_dict, feature_names)