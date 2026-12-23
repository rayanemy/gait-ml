"""Compare four models on people they have never seen.

- left foot: the original Isolation Forest (yaw/pitch/roll), trained on normal walking;
- symmetry: the same model, on the difference between the feet;
- classifier: logistic regression on both feet, trained on normal walking (NG) and walking
  with a knee orthosis (GWO);
- motion only: the same classifier without foot tilt, to check that it does not simply
  recognize how the sensors were attached.

    python src/evaluate.py                          # the 6 people in the repo, leaving one out each time
    python src/download_gaitex.py                   # 12 more GAITEX people (~370 MB)
    python src/evaluate.py --test-dir data/external # train on the 6, test on the 12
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
    "left foot": (tuple(f"{axis}_" for axis in AXES), False),
    "symmetry": (("sym_",), False),
    "classifier": (("L_", "R_"), True),
    "motion only": (("L_w", "R_w", "L_rhythm", "R_rhythm", "L_period", "R_period"), True),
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
        raise FileNotFoundError(f"No CSV in {', '.join(map(str, folders))}")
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
    parser = argparse.ArgumentParser(description="AUC on people the models have never seen.")
    parser.add_argument("--test-dir", type=Path, help="Folder of people who are not in the training data.")
    args = parser.parse_args()

    per_person = {}
    print("Flagged: recordings with more than half of their windows above the threshold.\n")
    print(f"{'model':12s} {'mean AUC per person (95% CI)':30s} {'pooled AUC':12s} flagged (normal, orthosis)")
    for name, (prefixes, supervised) in MODELS.items():
        extract = left_foot_features if name == "left foot" else two_feet_features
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
        print(f"{name:12s} {f'{aucs.mean():.3f} ({low:.2f} to {high:.2f})':30s} {overall:<12.3f} {counts}")
        per_person[name] = aucs

    print(f"\n{pd.DataFrame(per_person).round(2).to_string()}")


if __name__ == "__main__":
    main()
