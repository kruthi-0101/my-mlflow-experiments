import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np
# ─────────────────────────────────────────────
# 1. Configure MLflow to use a local SQLite DB
# ─────────────────────────────────────────────
mlflow.set_tracking_uri("sqlite:///mlflow.db")
# ─────────────────────────────────────────────
# 2. Create the experiment
# ─────────────────────────────────────────────
mlflow.set_experiment("my_fraud_models")
# ─────────────────────────────────────────────
# 3. Generate synthetic fraud dataset
# ─────────────────────────────────────────────
X, y = make_classification(
    n_samples=5000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    weights=[0.95, 0.05],   # imbalanced like real fraud data
    random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# ─────────────────────────────────────────────
# 4. Define the three models to train
# ─────────────────────────────────────────────
experiments = [
    {
        "name": "LogisticRegression_C0.1",
        "model": LogisticRegression(C=0.1, max_iter=1000, random_state=42),
        "params": {"model_type": "LogisticRegression", "C": 0.1, "max_iter": 1000}
    },
    {
        "name": "LogisticRegression_C10",
        "model": LogisticRegression(C=10.0, max_iter=1000, random_state=42),
        "params": {"model_type": "LogisticRegression", "C": 10.0, "max_iter": 1000}
    },
    {
        "name": "RandomForest_n50",
        "model": RandomForestClassifier(n_estimators=50, random_state=42),
        "params": {"model_type": "RandomForest", "n_estimators": 50, "random_state": 42}
    }
]
# ─────────────────────────────────────────────
# 5. Train each model and log to MLflow
# ─────────────────────────────────────────────
for exp in experiments:
    with mlflow.start_run(run_name=exp["name"]):
         # Train
        model = exp["model"]
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:, 1]
        # Compute metrics
        auc_roc = roc_auc_score(y_test, y_proba)
        auc_pr  = average_precision_score(y_test, y_proba)
        # Log hyperparameters
        mlflow.log_params(exp["params"])
        # Log metrics
        mlflow.log_metrics({"AUC_ROC": auc_roc, "AUC_PR": auc_pr})
        # Log the model and register it
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name="my_fraud_detector"
        )
        print(f"✅ {exp['name']} | AUC-ROC: {auc_roc:.4f} | AUC-PR: {auc_pr:.4f}")
print("\n🎉 All three runs logged successfully!\n")
# ─────────────────────────────────────────────
# 6. select_best_model() function
# ─────────────────────────────────────────────
def select_best_model():
    """
    Queries all runs in the my_fraud_models experiment,
    ranks them by AUC-PR, prints the winner and its metrics,
    and transitions the winning model to Staging in the registry.
    """
    client = MlflowClient()
    # Get the experiment by name
    experiment = client.get_experiment_by_name("my_fraud_models")
    if experiment is None:
        print("❌ Experiment 'my_fraud_models' not found.")
        return
    # Fetch all runs, sorted by AUC_PR descending
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.AUC_PR DESC"]
    )
    if not runs:
        print("❌ No runs found in the experiment.")
        return
    best_run = runs[0]
    best_run_id  = best_run.info.run_id
    best_auc_pr  = best_run.data.metrics["AUC_PR"]
    best_auc_roc = best_run.data.metrics["AUC_ROC"]
    best_name    = best_run.info.run_name
    print("=" * 50)
    print("🏆 BEST MODEL SELECTED")
    print("=" * 50)
    print(f"  Run Name : {best_name}")
    print(f"  Run ID   : {best_run_id}")
    print(f"  AUC-PR   : {best_auc_pr:.4f}")
    print(f"  AUC-ROC  : {best_auc_roc:.4f}")
    print("=" * 50)
    # Find the model version in registry that matches this run
    all_versions = client.search_model_versions("name='my_fraud_detector'")
    winner_version = None
    for v in all_versions:
        if v.run_id == best_run_id:
            winner_version = v.version
            break
    if winner_version is None:
        print("❌ Could not find a registered model version for the best run.")
        return
    # Transition winner to Staging
    client.transition_model_version_stage(
        name="my_fraud_detector",
        version=winner_version,
        stage="Staging",
        archive_existing_versions=True   # moves others to Archived
    )
    print(f"\n✅ Model version {winner_version} transitioned to → STAGING")
    print("   (All other versions archived automatically)\n")
# Run the selection function
# BONUS: 4th run with RF n_estimators=200
with mlflow.start_run(run_name="RandomForest_n200"):
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc_roc = roc_auc_score(y_test, y_proba)
    auc_pr  = average_precision_score(y_test, y_proba)
    mlflow.log_params({"model_type": "RandomForest", "n_estimators": 200, "random_state": 42})
    mlflow.log_metrics({"AUC_ROC": auc_roc, "AUC_PR": auc_pr})
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name="my_fraud_detector"
    )
    print(f"✅RandomForest_n200 | AUC-ROC: {auc_roc:.4f} | AUC-PR: {auc_pr:.4f}")
# Re-run selection — winner should now change to RF_n200
select_best_model()
