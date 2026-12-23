"""Compare deux modèles sur des personnes qu'ils n'ont jamais vues.

- pied gauche : Isolation Forest d'origine (yaw/pitch/roll), entraînée sur la marche normale ;
- asymétrie : même modèle, mais sur l'écart entre les deux pieds.

Chaque personne du dépôt est exclue à tour de rôle de l'entraînement :

    python src/evaluate.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import build_feature_table, periodic_activity_mask
from model import make_estimator
from preprocessing import AXES, load_imu_csv
from two_feet import two_feet_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS = {
    "pied gauche": tuple(f"{axis}_" for axis in AXES),
    "asymétrie": ("sym_",),
}


def left_foot_features(path: Path) -> pd.DataFrame:
    subject, condition = path.stem.split("registered_")[1].rsplit("_", 1)
    signal = load_imu_csv(path, source_name=path, label=int(condition == "gwo"))
    table, _ = build_feature_table(signal)
    table = table.loc[periodic_activity_mask(table)].reset_index(drop=True)
    return table.assign(subject_id=subject)


def load_people(extract, *folders: Path) -> pd.DataFrame:
    paths = sorted(path for folder in folders for path in folder.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"Aucun CSV dans {', '.join(map(str, folders))}")
    with ProcessPoolExecutor(max_workers=4) as pool:
        return pd.concat(pool.map(extract, paths), ignore_index=True)


def anomaly_scores(train: pd.DataFrame, person: pd.DataFrame, features: list[str]):
    normal = train.loc[train["label"] == 0, features]
    return -make_estimator().fit(normal).decision_function(person[features])


def evaluate(train: pd.DataFrame, tested: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.DataFrame:
    features = [column for column in train.columns if column.startswith(prefixes)]
    scored = []
    for subject, person in tested.groupby("subject_id"):
        others = train[train["subject_id"] != subject]
        scores = anomaly_scores(others, person, features)
        scored.append(person[["subject_id", "label"]].assign(score=scores))
    return pd.concat(scored, ignore_index=True)


def main() -> None:
    per_person = {}
    print(f"{'modèle':12s} {'AUC moyenne par personne (IC 95 %)':36s} AUC globale")
    for name, prefixes in MODELS.items():
        extract = left_foot_features if name == "pied gauche" else two_feet_features
        train = load_people(extract, DATA_DIR / "ng", DATA_DIR / "gwo")
        scored = evaluate(train, train, prefixes)

        aucs = scored.groupby("subject_id")[["label", "score"]].apply(
            lambda person: roc_auc_score(person["label"], person["score"])
        )
        draws = np.random.default_rng(0).choice(aucs, size=(5000, len(aucs))).mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        overall = roc_auc_score(scored["label"], scored["score"])
        print(f"{name:12s} {f'{aucs.mean():.3f} ({low:.2f} à {high:.2f})':36s} {overall:.3f}")
        per_person[name] = aucs

    print(f"\n{pd.DataFrame(per_person).round(2).to_string()}")


if __name__ == "__main__":
    main()
