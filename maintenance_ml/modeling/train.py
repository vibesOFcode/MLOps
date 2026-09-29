"""À compléter selon l'énoncé et docs/contrat.md. Exécuter depuis la racine."""
from pathlib import Path
import argparse
import hashlib
import platform
import subprocess
import joblib
import mlflow
import yaml
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]


def validate(config):
    path = ROOT / "data" / "raw" / "machines.csv"
    frame = pd.read_csv(path)

    # --- Schéma figé selon make inspect-data ---
    expected_columns = {
        "machine_id",
        "machine_type",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "machine_failure",
    }
    numeric_sensor_columns = [
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    ]
    valid_machine_types = {"A", "B", "C"}

    # 1. Colonnes présentes
    missing_cols = expected_columns - set(frame.columns)
    if missing_cols:
        raise ValueError(f"Colonnes manquantes dans le CSV : {missing_cols}")

    # 2. Aucune valeur manquante
    if frame.isna().any().any():
        cols_with_na = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Valeurs manquantes détectées dans : {cols_with_na}")

    # 3. machine_id unique
    if frame["machine_id"].duplicated().any():
        n_dup = frame["machine_id"].duplicated().sum()
        raise ValueError(f"machine_id non unique : {n_dup} doublon(s)")

    # 4. machine_type dans A/B/C
    invalid_types = set(frame["machine_type"].unique()) - valid_machine_types
    if invalid_types:
        raise ValueError(f"machine_type invalide(s) : {invalid_types}")

    # 5. Cible contient les deux classes 0/1
    target_classes = set(frame["machine_failure"].unique())
    if target_classes != {0, 1}:
        raise ValueError(
            f"machine_failure doit contenir exactement {{0, 1}}, trouvé : {target_classes}"
        )

    for col in numeric_sensor_columns:
        if not np.isfinite(frame[col]).all():
            raise ValueError(f"Valeurs non finies (inf/-inf) dans : {col}")

    return frame


def prepare(frame, config):
    """Retourner X_train, X_test, y_train, y_test. Exclure cible et machine_id."""
    X = frame.drop(columns=["machine_failure", "machine_id"])
    y = frame["machine_failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["test_size"],
        random_state=config["seed"],
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def train(X_train, y_train, config):
    """Construire et ajuster le Pipeline exclusivement sur le train; le retourner."""
    cat = ["machine_type"]
    num = [c for c in X_train.columns if c not in cat]

    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])

    model = LogisticRegression(
        C=config["model"]["C"],
        max_iter=config["model"]["max_iter"],
    )

    pipe = Pipeline([
        ("preprocess", prep),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)

    return pipe


def evaluate(model, X_test, y_test, config):
    """Retourner metrics, confusion et liste d'analyses de seuils (voir contrat)."""

    # --- Probabilités une seule fois, jamais de réentraînement ---
    positive = list(model.classes_).index(1)
    probabilities = model.predict_proba(X_test)[:, positive]

    # --- Métriques au seuil de référence (0.50) ---
    threshold = config["decision_threshold"]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    confusion = {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    # --- Analyse des six seuils, sans réentraîner ---
    costs = config["business_costs"]
    n_rows = len(y_test)
    thresholds_analysis = []

    for t in config["analysis_thresholds"]:
        preds_t = (probabilities >= t).astype(int)

        tn_t, fp_t, fn_t, tp_t = confusion_matrix(
            y_test, preds_t, labels=[0, 1]
        ).ravel()

        cost = costs["false_negative"] * fn_t + costs["false_positive"] * fp_t
        alert_rate = (tp_t + fp_t) / n_rows

        thresholds_analysis.append({
            "threshold": t,
            "accuracy": accuracy_score(y_test, preds_t),
            "precision": precision_score(y_test, preds_t, zero_division=0),
            "recall": recall_score(y_test, preds_t, zero_division=0),
            "f1": f1_score(y_test, preds_t, zero_division=0),
            "TN": int(tn_t),
            "FP": int(fp_t),
            "FN": int(fn_t),
            "TP": int(tp_t),
            "cost": int(cost),
            "alert_rate": alert_rate,
        })

    return metrics, confusion, thresholds_analysis

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False))


def class_distribution(y_train, y_test):
    def counts(y):
        vc = y.value_counts()
        total = len(y)
        return {
            "0": int(vc.get(0, 0)),
            "1": int(vc.get(1, 0)),
            "total": total,
            "failure_rate": float(vc.get(1, 0) / total),
        }
    return {"train": counts(y_train), "test": counts(y_test)}
    
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/train.yaml").read_text())
    frame = validate(config)
    print(f"DATA OK : {len(frame)} lignes")
    if args.check_data:
        return

    X_train, X_test, y_train, y_test = prepare(frame, config)
    model = train(X_train, y_train, config)
    metrics, confusion, thresholds = evaluate(model, X_test, y_test, config)
    class_dist = class_distribution(y_train, y_test)

    # --- Refuser un run avec du code/config non committé ---
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if dirty:
        raise RuntimeError("Committez le code et la configuration avant le run")

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run() as run:
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump(model, ROOT / "models/model.joblib")

        write_json(ROOT / "reports/metrics.json", metrics)
        write_json(ROOT / "reports/confusion_matrix.json", confusion)
        write_json(ROOT / "reports/threshold_analysis.json", thresholds)
        write_json(ROOT / "reports/class_distribution.json", class_dist)

        mlflow.log_params({
            "seed": config["seed"],
            "test_size": config["test_size"],
            "model_type": config["model"]["type"],
            "C": config["model"]["C"],
            "max_iter": config["model"]["max_iter"],
            "decision_threshold": config["decision_threshold"],
        })
        mlflow.log_metrics(metrics)

        manifest = {
            "run_id": run.info.run_id,
            "data_sha256": sha(ROOT / "data/raw/machines.csv"),
            "config_sha256": sha(ROOT / "configs/train.yaml"),
            "code_sha256": sha(ROOT / "maintenance_ml/modeling/train.py"),
            "lock_sha256": sha(ROOT / "uv.lock"),
            "model_sha256": sha(ROOT / "models/model.joblib"),
            "git_commit": commit,
            "git_dirty": dirty,
            "python_version": platform.python_version(),
            "seed": config["seed"],
            "test_size": config["test_size"],
            "model": config["model"],
            "decision_threshold": config["decision_threshold"],
            "metrics": metrics,
            "artifact": "models/model.joblib",
            "fit_rows": len(X_train),
        }
        write_json(ROOT / "models/run_manifest.json", manifest)

        for relative in (
            "models/model.joblib", "models/run_manifest.json",
            "reports/metrics.json", "reports/confusion_matrix.json",
            "reports/threshold_analysis.json", "reports/class_distribution.json",
            "configs/train.yaml",
        ):
            mlflow.log_artifact(str(ROOT / relative), artifact_path="evidence")


if __name__ == "__main__":
    main()
