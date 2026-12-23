"""Features des deux pieds, indépendantes de la direction de la marche.

Les angles yaw/pitch/roll du pied gauche dépendent de la direction dans laquelle la
personne marche. Ici, on part des quaternions des deux pieds et on calcule :

- la vitesse angulaire dans le repère du pied (ce que mesure un gyroscope) ;
- la direction de la gravité dans le repère du pied (son inclinaison) ;
- pour chaque statistique, l'écart absolu entre les deux pieds (colonnes ``sym_``).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp


FS = 100.0
MIN_FS = 40.0
WINDOW_S = 2.0
STEP_S = 0.5
LOWPASS_HZ = 12.0
MIN_RHYTHM = 0.30
MIN_RELATIVE_ENERGY = 0.30
FEET = {"L": "Left", "R": "Right"}


def read_recording(source) -> pd.DataFrame:
    """Lit les quaternions des deux pieds et les ramène à 100 Hz si nécessaire."""
    df = pd.read_csv(source)
    time_column = next((c for c in ("time [s]", "time_s", "time") if c in df.columns), None)
    if time_column is None:
        raise ValueError("Colonne de temps manquante : time [s], time_s ou time.")
    columns = {foot: [f"XSens_Foot_{foot}_Q{axis}" for axis in "XYZW"] for foot in FEET.values()}
    missing = [c for names in columns.values() for c in names if c not in df.columns]
    if missing:
        raise ValueError(f"Il faut les quaternions des deux pieds. Colonnes manquantes : {', '.join(missing)}")

    quaternions = [c for names in columns.values() for c in names]
    df = df[[time_column, *quaternions]].apply(pd.to_numeric, errors="coerce").dropna()
    df = df.rename(columns={time_column: "time_s"}).sort_values("time_s")
    df = df.drop_duplicates("time_s").reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("Enregistrement vide ou trop court.")
    df["time_s"] -= df["time_s"].iloc[0]

    steps = np.diff(df["time_s"])
    if np.allclose(steps, 1 / FS, atol=1e-3):
        return df
    if np.median(steps) > 1 / MIN_FS:
        raise ValueError(f"Fréquence trop basse : il faut au moins {MIN_FS:.0f} mesures par seconde.")

    resampled = pd.DataFrame({"time_s": np.arange(0.0, df["time_s"].iloc[-1], 1 / FS)})
    for names in columns.values():
        interpolate = Slerp(df["time_s"], Rotation.from_quat(df[names].to_numpy()))
        resampled[names] = interpolate(resampled["time_s"]).as_quat()
    return resampled


def foot_signals(df: pd.DataFrame, foot: str) -> tuple[np.ndarray, np.ndarray]:
    """Vitesse angulaire (deg/s) et direction de la gravité, dans le repère du pied."""
    rotation = Rotation.from_quat(df[[f"XSens_Foot_{foot}_Q{axis}" for axis in "XYZW"]].to_numpy())
    step = (rotation[:-1].inv() * rotation[1:]).as_rotvec()
    angular_velocity = np.rad2deg(np.vstack([step, step[-1]])) * FS
    gravity = rotation.inv().apply([0.0, 0.0, 1.0])

    sos = butter(4, LOWPASS_HZ, fs=FS, output="sos")
    return sosfiltfilt(sos, angular_velocity, axis=0), sosfiltfilt(sos, gravity, axis=0)


def _rhythm(values: np.ndarray) -> tuple[float, float]:
    """Force et durée du cycle de marche, par autocorrélation entre 0,6 et 1,5 s."""
    centered = values - values.mean()
    autocorr = np.correlate(centered, centered, "full")[len(centered) - 1 :]
    autocorr = autocorr / (autocorr[0] + 1e-12)
    lag = 60 + int(np.argmax(autocorr[60:150]))
    return float(autocorr[lag]), lag / FS


def _foot_features(angular_velocity: np.ndarray, gravity: np.ndarray) -> dict[str, float]:
    magnitude = np.linalg.norm(angular_velocity, axis=1)
    rhythm, period = _rhythm(magnitude)
    features = {
        "rhythm": rhythm,
        "period": period,
        "wmag_rms": float(np.sqrt(np.mean(magnitude**2))),
    }
    for i, axis in enumerate("xyz"):
        for name, values in (("w", angular_velocity[:, i]), ("g", gravity[:, i])):
            for q in (5, 50, 95):
                features[f"{name}{axis}_p{q}"] = float(np.percentile(values, q))
            features[f"{name}{axis}_std"] = float(values.std())
    return features


def window_features(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par fenêtre (2 s, pas de 0,5 s) : colonnes L_, R_, sym_ et is_walking."""
    window, step = int(WINDOW_S * FS), int(STEP_S * FS)
    if len(df) < window:
        raise ValueError(f"Enregistrement trop court : il faut au moins {WINDOW_S:.0f} secondes.")

    signals = {side: foot_signals(df, foot) for side, foot in FEET.items()}
    rows = []
    for start in range(0, len(df) - window + 1, step):
        part = slice(start, start + window)
        sides = {side: _foot_features(w[part], g[part]) for side, (w, g) in signals.items()}
        row = {"start_s": start / FS, "end_s": (start + window) / FS}
        for side, values in sides.items():
            row.update({f"{side}_{name}": value for name, value in values.items()})
        for name in sides["L"]:
            row[f"sym_{name}"] = abs(abs(sides["L"][name]) - abs(sides["R"][name]))
        rows.append(row)

    table = pd.DataFrame(rows)
    threshold = MIN_RELATIVE_ENERGY * np.percentile(table["L_wmag_rms"], 90)
    table["is_walking"] = (table["L_wmag_rms"] > threshold) & (table["L_rhythm"] > MIN_RHYTHM)
    return table


def two_feet_features(csv_path: str | Path) -> pd.DataFrame:
    """Fenêtres de marche d'un fichier GAITEX, avec la personne et le type de marche."""
    csv_path = Path(csv_path)
    match = re.search(r"registered_(.+)_(ng|gwo)$", csv_path.stem, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Nom de fichier inattendu : {csv_path.name}")
    table = window_features(read_recording(csv_path))
    table = table[table["is_walking"]].drop(columns="is_walking").reset_index(drop=True)
    return table.assign(subject_id=match.group(1), label=int(match.group(2).lower() == "gwo"))
