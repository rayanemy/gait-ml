from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_signal(df: pd.DataFrame, axes: list[str] | None = None):
    axes = axes or ["yaw", "pitch", "roll"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for axis in axes:
        if axis in df.columns:
            ax.plot(df["time_s"], df[axis], label=axis)
    ax.set_title("Cleaned IMU signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (degrees)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    return fig


def plot_scores(scores: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(scores["center_s"], scores["anomaly_score"], label="Anomaly score")
    ax.axhline(0.0, color="black", linewidth=1, linestyle="--", label="Model threshold")
    ax.set_title("Anomaly score per window")
    ax.set_xlabel("Window center (s)")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True, alpha=0.25)
    return fig


def plot_overlay(df: pd.DataFrame, scores: pd.DataFrame, axes: list[str] | None = None):
    axes = axes or ["yaw", "pitch", "roll"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for axis in axes:
        if axis in df.columns:
            ax.plot(df["time_s"], df[axis], label=axis)
    for _, row in scores[scores["is_anomaly"]].iterrows():
        ax.axvspan(row["start_s"], row["end_s"], color="#c43e3e", alpha=0.15)
    ax.set_title("Signal with abnormal zones")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (degrees)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    return fig
