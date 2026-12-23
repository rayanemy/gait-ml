"""Compare quatre modèles sur des personnes qu'ils n'ont jamais vues.

- pied gauche : Isolation Forest d'origine (yaw/pitch/roll), entraînée sur la marche normale ;
- asymétrie : même modèle, mais sur l'écart entre les deux pieds ;
- classifieur : régression logistique sur les deux pieds, entraînée sur la marche normale (NG)
  et la marche avec orthèse (GWO) ;
- mouvement : même classifieur sans l'inclinaison des pieds, pour vérifier qu'il ne se contente
  pas de reconnaître la façon dont les capteurs ont été fixés.

    python src/evaluate.py                          # 6 personnes du dépôt, une exclue à tour de rôle
    python src/download_gaitex.py                   # 12 autres personnes de GAITEX (~370 Mo)
    python src/evaluate.py --test-dir data/external # entraînement sur les 6, test sur les 12
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from classifier import make_classifier
from features import build_feature_table, periodic_activity_mask
from model import make_estimator
from preprocessing import AXES, load_imu_csv
from two_feet import two_feet_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS = {
    "pied gauche": (tuple(f"{axis}_" for axis in AXES), False),
    "asymétrie": (("sym_",), False),
    "classifieur": (("L_", "R_"), True),
    "mouvement": (("L_w", "R_w", "L_rhythm", "R_rhythm", "L_period", "R_period"), True),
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


def anomaly_scores(train: pd.DataFrame, person: pd.DataFrame, features: list[str], supervised: bool):
    if supervised:
        return make_classifier().fit(train[features], train["label"]).decision_function(person[features])
    normal = train.loc[train["label"] == 0, features]
    return -make_estimator().fit(normal).decision_function(person[features])


def evaluate(train: pd.DataFrame, tested: pd.DataFrame, prefixes: tuple[str, ...], supervised: bool) -> pd.DataFrame:
    features = [column for column in train.columns if column.startswith(prefixes)]
    scored = []
    for subject, person in tested.groupby("subject_id"):
        others = train[train["subject_id"] != subject]
        scores = anomaly_scores(others, person, features, supervised)
        scored.append(person[["subject_id", "label"]].assign(score=scores))
    return pd.concat(scored, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="AUC sur des personnes jamais vues.")
    parser.add_argument("--test-dir", type=Path, help="Dossier de personnes absentes de l'entraînement.")
    args = parser.parse_args()

    per_person = {}
    print("Signalés : enregistrements dont plus de la moitié des fenêtres dépassent le seuil.\n")
    print(f"{'modèle':12s} {'AUC moyenne par personne (IC 95 %)':36s} {'AUC globale':13s} signalés (normal, orthèse)")
    for name, (prefixes, supervised) in MODELS.items():
        extract = left_foot_features if name == "pied gauche" else two_feet_features
        train = load_people(extract, DATA_DIR / "ng", DATA_DIR / "gwo")
        tested = load_people(extract, args.test_dir) if args.test_dir else train
        scored = evaluate(train, tested, prefixes, supervised)

        aucs = scored.groupby("subject_id")[["label", "score"]].apply(
            lambda person: roc_auc_score(person["label"], person["score"])
        )
        draws = np.random.default_rng(0).choice(aucs, size=(5000, len(aucs))).mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        overall = roc_auc_score(scored["label"], scored["score"])
        flagged = (scored["score"] > 0).groupby([scored["label"], scored["subject_id"]]).mean() > 0.5
        counts = f"{flagged[0].sum()}/{len(flagged[0])}, {flagged[1].sum()}/{len(flagged[1])}"
        print(f"{name:12s} {f'{aucs.mean():.3f} ({low:.2f} à {high:.2f})':36s} {overall:<13.3f} {counts}")
        per_person[name] = aucs

    print(f"\n{pd.DataFrame(per_person).round(2).to_string()}")


if __name__ == "__main__":
    main()
