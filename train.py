"""
Train ML Models for Edge AI Predictive Maintenance.

This script trains FOUR models for a complete edge AI pipeline:
  1. Random Forest Classifier — health state classification (Normal/Warning/Failure)
  2. Isolation Forest — unsupervised anomaly scoring (continuous 0.0–1.0)
  3. StandardScaler — feature normalization for Isolation Forest
  4. Gradient Boosting Regressor — Remaining Useful Life (RUL) estimation

All models are optimized for edge deployment: lightweight, single-threaded, no GPU.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, mean_absolute_error
import joblib


def _generate_rul_targets(labels):
    """
    Generate synthetic Remaining Useful Life (RUL) targets from label sequence.

    Approach: walk the label sequence in reverse. Every time we see a Failure,
    reset the RUL counter to 0. Then count upward as we move back through
    Warning and Normal states. This simulates how RUL decreases as a machine
    approaches failure.

    Returns an array of RUL values (in simulated hours).
    """
    n = len(labels)
    rul = np.zeros(n, dtype=float)

    # Walk backwards: distance to next Failure
    distance_to_failure = n  # large default if no Failure seen yet
    for i in range(n - 1, -1, -1):
        if labels[i] == "Failure":
            distance_to_failure = 0
        rul[i] = distance_to_failure
        distance_to_failure += 1

    # Scale to realistic hours:
    #   - Failure rows = 0–5 hours
    #   - Warning rows ~ 10–50 hours
    #   - Normal rows ~ 50–150 hours
    # We cap at 150 hours and add noise for realism
    max_rul = 150.0
    rul = np.clip(rul, 0, max_rul)

    # Add Gaussian noise (±3 hours) for realism
    noise = np.random.normal(0, 3, n)
    rul = np.clip(rul + noise, 0, max_rul)

    return np.round(rul, 1)


def run_training():
    """Load data, train all models, evaluate, and save artifacts."""
    print("=" * 60)
    print("  STEP 2: Training Edge AI Models")
    print("=" * 60)

    # --- Load data ---
    data_path = os.path.join("data", "sensor_data.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Sensor data not found at '{data_path}'. "
            "Run 'python generate_data.py' first."
        )

    df = pd.read_csv(data_path)
    print(f"\n📊 Loaded {len(df)} rows from {data_path}")

    # --- Prepare features and target ---
    feature_columns = ["vibration", "temperature", "pressure", "rpm"]
    X = df[feature_columns].values
    y_raw = df["label"].values

    # Encode labels: Failure=0, Normal=1, Warning=2
    le = LabelEncoder()
    le.fit(["Normal", "Warning", "Failure"])
    y = le.transform(y_raw)

    print(f"   Features: {feature_columns}")
    print(f"   Classes:  {list(le.classes_)} → {list(range(len(le.classes_)))}")

    # --- Train/Test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n   Train set: {len(X_train)} samples")
    print(f"   Test set:  {len(X_test)} samples")

    # ════════════════════════════════════════════════════════════════
    # MODEL 1: Random Forest Classifier (health state classification)
    # ════════════════════════════════════════════════════════════════
    print("\n🔧 [1/4] Training RandomForestClassifier (n_estimators=25, edge-optimized)...")
    rf_model = RandomForestClassifier(n_estimators=25, random_state=42, n_jobs=1)
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"   ✅ Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"\n   📋 Classification Report:")
    print("-" * 55)
    target_names = [str(cls) for cls in le.classes_]
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Feature importances
    importances = rf_model.feature_importances_
    print("   📊 Feature Importances:")
    for feat, imp in sorted(zip(feature_columns, importances), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"     {feat:>12s}: {imp:.4f} {bar}")

    # ════════════════════════════════════════════════════════════════
    # MODEL 2: StandardScaler (feature normalization)
    # ════════════════════════════════════════════════════════════════
    print("\n🔧 [2/4] Fitting StandardScaler for feature normalization...")
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   ✅ Scaler fitted on training data.")

    # ════════════════════════════════════════════════════════════════
    # MODEL 3: Isolation Forest (unsupervised anomaly detection)
    # ════════════════════════════════════════════════════════════════
    print("\n🔧 [3/4] Training IsolationForest (n_estimators=50, contamination=0.15)...")

    # Train only on Normal data — anomalies are deviations from normal
    normal_mask_train = (y_train == le.transform(["Normal"])[0])
    X_train_normal_scaled = X_train_scaled[normal_mask_train]

    iso_forest = IsolationForest(
        n_estimators=50,
        contamination=0.15,
        random_state=42,
        n_jobs=1
    )
    iso_forest.fit(X_train_normal_scaled)

    # Evaluate: score_samples returns negative values; more negative = more anomalous
    iso_scores_test = iso_forest.score_samples(X_test_scaled)
    # Convert to 0-1 range: clip to [-0.5, 0.5], then normalize
    iso_scores_norm = np.clip(-iso_scores_test, 0, 1)

    print(f"   ✅ Isolation Forest trained on {len(X_train_normal_scaled)} Normal samples.")
    print(f"   Score range on test set: [{iso_scores_norm.min():.3f}, {iso_scores_norm.max():.3f}]")

    # Show average anomaly score per class
    for cls_name in le.classes_:
        cls_idx = le.transform([cls_name])[0]
        cls_mask = (y_test == cls_idx)
        if cls_mask.sum() > 0:
            avg_score = iso_scores_norm[cls_mask].mean()
            print(f"     Avg anomaly score for {cls_name:>8s}: {avg_score:.3f}")

    # ════════════════════════════════════════════════════════════════
    # MODEL 4: Gradient Boosting Regressor (Remaining Useful Life)
    # ════════════════════════════════════════════════════════════════
    print("\n🔧 [4/4] Training GradientBoostingRegressor for RUL estimation...")

    # Generate RUL targets from label sequence
    rul_targets = _generate_rul_targets(list(y_raw))

    # Train RUL model using sensor features + RF probabilities as extra features
    # For training, we compute RF probabilities on ALL data
    rf_proba_all = rf_model.predict_proba(X)
    X_rul = np.hstack([X, rf_proba_all])  # 4 sensor + 3 probability features = 7 features

    X_rul_train, X_rul_test, rul_train, rul_test = train_test_split(
        X_rul, rul_targets, test_size=0.20, random_state=42
    )

    rul_model = GradientBoostingRegressor(
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        random_state=42
    )
    rul_model.fit(X_rul_train, rul_train)

    rul_pred = rul_model.predict(X_rul_test)
    rul_mae = mean_absolute_error(rul_test, rul_pred)

    print(f"   ✅ RUL Model trained.")
    print(f"   MAE: {rul_mae:.2f} hours")
    print(f"   Predicted RUL range: [{rul_pred.min():.1f}, {rul_pred.max():.1f}] hours")

    # ════════════════════════════════════════════════════════════════
    # Save all model artifacts
    # ════════════════════════════════════════════════════════════════
    os.makedirs("model", exist_ok=True)

    artifacts = {
        "rf_model.pkl": rf_model,
        "label_encoder.pkl": le,
        "scaler.pkl": scaler,
        "isolation_forest.pkl": iso_forest,
        "rul_model.pkl": rul_model,
    }

    print("\n💾 Saving model artifacts:")
    for filename, obj in artifacts.items():
        path = os.path.join("model", filename)
        joblib.dump(obj, path)
        size_kb = os.path.getsize(path) / 1024
        print(f"   {filename:<25s} → {size_kb:.1f} KB")

    print("=" * 60)

    return rf_model, le, accuracy


if __name__ == "__main__":
    run_training()
