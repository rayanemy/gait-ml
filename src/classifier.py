"""Classifieur de marche à deux pieds : marche normale (NG) ou avec orthèse (GWO).

    python src/classifier.py   # recalcule data/processed/two_feet_features.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from two_feet import two_feet_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FEATURES_CSV = DATA_DIR / "processed" / "two_feet_features.csv"
THRESHOLD = 0.5


def make_classifier() -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [column for column in table.columns if column.startswith(("L_", "R_"))]


def build_training_features() -> pd.DataFrame:
    paths = sorted((DATA_DIR / "ng").glob("*.csv")) + sorted((DATA_DIR / "gwo").glob("*.csv"))
    if not paths:
        raise FileNotFoundError("Aucun CSV dans data/ng et data/gwo.")
    table = pd.concat([two_feet_features(path) for path in paths], ignore_index=True)
    table = table[["subject_id", "label", "start_s", *feature_columns(table)]].round(5)
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(FEATURES_CSV, index=False)
    return table


def load_training_features() -> pd.DataFrame:
    return pd.read_csv(FEATURES_CSV) if FEATURES_CSV.exists() else build_training_features()


def train_classifier(table: pd.DataFrame, excluded_subject: str | None = None) -> Pipeline:
    """Entraîne sur toutes les personnes, sauf celle qui sera testée."""
    train = table[table["subject_id"] != excluded_subject]
    return make_classifier().fit(train[feature_columns(table)], train["label"])


def score_windows(classifier: Pipeline, windows: pd.DataFrame) -> pd.DataFrame:
    """Score entre 0 et 1 pour chaque fenêtre de marche ; vide pour les autres."""
    result = windows[["start_s", "end_s", "is_walking"]].copy()
    walking = windows["is_walking"]
    if not walking.any():
        raise ValueError("Aucune marche régulière détectée dans cet enregistrement.")
    features = windows.loc[walking, list(classifier.feature_names_in_)]
    result.loc[walking, "score"] = classifier.predict_proba(features)[:, 1]
    result["is_impaired"] = result["score"] > THRESHOLD
    return result


if __name__ == "__main__":
    print(f"{len(build_training_features())} fenêtres de marche : {FEATURES_CSV}")
