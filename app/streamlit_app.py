from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from classifier import DATA_DIR, THRESHOLD, load_training_features, score_windows, train_classifier
from two_feet import FEET, FS, STEP_S, foot_signals, read_recording, window_features


WALKS = {
    "Marche avec orthèse": "gwo",
    "Marche normale": "ng",
}
FOOT_STYLE = {"L": ("Pied gauche", "#2563eb"), "R": ("Pied droit", "#16a34a")}
IMPAIRED_COLOR = "#dc2626"
DISPLAY_S = 15.0


st.set_page_config(
    page_title="Semelle connectée - Détection IMU",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
      --fallback-accent: #2563eb;
      --fallback-accent-2: #16a34a;
      --fallback-warning: #b45309;
      --fallback-danger: #b91c1c;
      --fallback-ink: currentColor;
      --fallback-surface: color-mix(in srgb, currentColor 5%, transparent);
      --fallback-surface-strong: color-mix(in srgb, currentColor 8%, transparent);
      --accent: var(--primary-color, var(--fallback-accent));
      --accent-2: var(--fallback-accent-2);
      --warning: var(--fallback-warning);
      --danger: var(--fallback-danger);
      --ink: var(--text-color, var(--fallback-ink));
      --muted: color-mix(in srgb, var(--text-color, var(--fallback-ink)) 68%, transparent);
      --line: color-mix(in srgb, var(--text-color, var(--fallback-ink)) 20%, transparent);
      --soft: transparent;
      --surface: var(--secondary-background-color, var(--fallback-surface));
      --surface-strong: color-mix(
        in srgb,
        var(--secondary-background-color, var(--fallback-surface-strong)) 88%,
        var(--background-color, var(--fallback-surface-strong))
      );
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --fallback-accent: #60a5fa;
        --fallback-accent-2: #22c55e;
        --fallback-warning: #f59e0b;
        --fallback-danger: #f87171;
      }
    }
    .main .block-container {
      padding-top: 1.0rem;
      max-width: 1180px;
    }
    h1, h2, h3 {
      letter-spacing: 0;
      color: var(--ink);
    }
    .project-kicker {
      color: var(--accent);
      font-weight: 700;
      font-size: 0.86rem;
      text-transform: uppercase;
      letter-spacing: 0.02em;
      margin-bottom: 0.2rem;
    }
    .lead {
      color: var(--muted);
      font-size: 1.04rem;
      line-height: 1.6;
      margin: 0.15rem 0 0.95rem 0;
      max-width: 880px;
    }
    .section-band {
      background: var(--soft);
      border-top: 2px solid var(--line);
      border-bottom: 0px solid var(--line);
      padding: 0.9rem 1rem;
      margin: 1.1rem 0;
    }
    .status-box {
      border: 1px solid var(--line);
      border-left: 5px solid var(--accent);
      border-radius: 6px;
      padding: 0.85rem 1rem;
      background: var(--surface-strong);
      color: var(--ink);
      margin: 0 0 1rem;
    }
    .status-box strong {
      display: block;
      margin-bottom: 0.2rem;
    }
    .normal-box {
      border-left-color: var(--accent-2);
      background: color-mix(in srgb, var(--accent-2) 10%, var(--surface-strong));
    }
    .anomaly-box {
      border-left-color: var(--danger);
      background: color-mix(in srgb, var(--danger) 10%, var(--surface-strong));
    }
    .pipeline {
      display: flex;
      align-items: stretch;
      gap: 0.65rem;
      margin: 1rem 0 1.25rem 0;
      flex-wrap: wrap;
    }
    .pipeline-step {
      flex: 1 1 145px;
      min-width: 145px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--surface);
      padding: 0.78rem 0.85rem;
    }
    .pipeline-step strong {
      display: block;
      color: var(--ink);
      font-size: 0.96rem;
      margin-bottom: 0.2rem;
    }
    .pipeline-step span {
      color: var(--muted);
      font-size: 0.86rem;
      line-height: 1.25;
    }
    .explain-box {
      border: 1px solid var(--line);
      border-left: 4px solid var(--accent);
      border-radius: 6px;
      padding: 0.75rem 0.9rem;
      margin: 0.75rem 0 1rem 0;
      background: var(--surface-strong);
      color: var(--ink);
    }
    .explain-box strong {
      display: block;
      margin-bottom: 0.25rem;
    }
    .explain-box p {
      margin: 0;
      color: var(--muted);
      line-height: 1.45;
    }
    .pipeline-arrow {
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--muted);
      font-weight: 800;
      min-width: 1.2rem;
    }
    @media (max-width: 720px) {
      .pipeline-arrow {
        display: none;
      }
    }
    .stMetric,
    div[data-testid="stMetric"] {
      background: var(--surface-strong) !important;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0.65rem 0.75rem;
      color: var(--ink);
    }
    div[data-testid="stMetric"] * {
      background: transparent !important;
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p {
      color: var(--muted) !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div,
    div[data-testid="stMetricValue"] p {
      color: var(--ink) !important;
    }
    .stButton>button {
      border-radius: 6px;
      font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def training_table() -> pd.DataFrame:
    return load_training_features()


def explain(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="explain-box">
          <strong>{title}</strong>
          <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f'<div class="section-band"><strong>{title}</strong></div>', unsafe_allow_html=True)


def pipeline_diagram() -> None:
    steps = [
        ("Deux pieds", "un capteur par pied"),
        ("Mouvement", "rotation et inclinaison"),
        ("Fenêtres de 2 s", "marche régulière seulement"),
        ("Classifieur", "marche normale ou altérée"),
    ]
    boxes = [f'<div class="pipeline-step"><strong>{name}</strong><span>{text}</span></div>' for name, text in steps]
    st.markdown(
        f'<div class="pipeline">{"<div class=pipeline-arrow>&rarr;</div>".join(boxes)}</div>',
        unsafe_allow_html=True,
    )


def show_figure(fig: go.Figure, title: str, y_title: str, **layout) -> None:
    dark = st.get_option("theme.base") == "dark"
    grid = {"gridcolor": "rgba(148,163,184,0.28)", "zerolinecolor": "rgba(148,163,184,0.45)"}
    fig.update_layout(
        title=title,
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc" if dark else "#172033"},
        height=380,
        margin={"l": 20, "r": 20, "t": 55, "b": 35},
        **layout,
    )
    fig.update_xaxes(title="Temps (s)", **grid)
    fig.update_yaxes(title=y_title, **grid)
    st.plotly_chart(fig, width="stretch")


def plot_scores(walking: pd.DataFrame) -> None:
    fig = go.Figure(
        go.Scatter(
            x=(walking["start_s"] + walking["end_s"]) / 2,
            y=walking["score"],
            mode="markers",
            marker={"size": 7, "color": walking["is_impaired"].map({True: IMPAIRED_COLOR, False: "#2563eb"})},
        )
    )
    fig.add_hline(y=THRESHOLD, line_dash="dash", line_color="#64748b", annotation_text="seuil")
    fig.update_yaxes(range=[-0.03, 1.03])
    show_figure(fig, "Score de chaque fenêtre de marche", "Score")


def flagged_zones(windows: pd.DataFrame) -> list[tuple[float, float]]:
    """Regroupe les fenêtres altérées qui se suivent."""
    zones: list[tuple[float, float]] = []
    for start, end in windows.loc[windows["is_impaired"], ["start_s", "end_s"]].itertuples(index=False):
        if zones and start - zones[-1][1] <= STEP_S:
            zones[-1] = (zones[-1][0], end)
        else:
            zones.append((start, end))
    return zones


def plot_feet(recording: pd.DataFrame, windows: pd.DataFrame) -> None:
    fig = go.Figure()
    for side, (name, color) in FOOT_STYLE.items():
        angular_velocity, _ = foot_signals(recording, FEET[side])
        speed = np.linalg.norm(angular_velocity, axis=1)[::2]
        fig.add_trace(go.Scatter(x=np.arange(len(speed)) * 2 / FS, y=speed, name=name, line={"width": 2, "color": color}))
    for start, end in flagged_zones(windows):
        fig.add_vrect(x0=start, x1=end, fillcolor=IMPAIRED_COLOR, opacity=0.12, line_width=0, layer="below")

    first = windows["is_impaired"] if windows["is_impaired"].any() else windows["is_walking"]
    start = float(windows.loc[first, "start_s"].iloc[0])
    fig.update_xaxes(range=[start, start + DISPLAY_S])
    show_figure(fig, "Vitesse de rotation de chaque pied", "Degrés par seconde", legend={"orientation": "h", "y": 1.12})


table = training_table()
subjects = sorted(table["subject_id"].unique())

with st.sidebar:
    st.header("Marche à analyser")
    source_choice = st.radio("Source", ["Personne du jeu GAITEX", "Mon fichier CSV"])
    subject = walk = uploaded_file = None
    if source_choice == "Personne du jeu GAITEX":
        subject = st.selectbox("Personne", subjects, format_func=str.capitalize)
        walk = st.radio("Marche", list(WALKS))
        st.caption("Le modèle est réentraîné sans la personne choisie : il ne l'a donc jamais vue.")
    else:
        uploaded_file = st.file_uploader(
            "Fichier CSV",
            type=["csv"],
            help="Une colonne de temps en secondes et les quaternions des deux pieds : "
            "XSens_Foot_Left_QX/QY/QZ/QW et XSens_Foot_Right_QX/QY/QZ/QW.",
        )
        st.caption("Il faut les deux pieds, avec au moins 40 mesures par seconde.")
    run_button = st.button("Analyser", type="primary", width="stretch", key="run_analysis")


st.markdown('<div class="project-kicker">Semelle connectée (P2I2 - 221C)</div>', unsafe_allow_html=True)
st.title("Détection de marche altérée avec deux capteurs")
st.markdown(
    """
    <p class="lead">
    Démonstration machine learning par <a href="https://github.com/rayanemy" target="_blank">@rayanemy</a> : le modèle compare
    le mouvement des deux pieds pour distinguer une marche normale d'une marche avec un genou bloqué par une orthèse.
    </p>
    """,
    unsafe_allow_html=True,
)
pipeline_diagram()

section("1. Fiabilité du modèle")
columns = st.columns(4)
columns[0].metric("AUC moyenne par personne", "0,98")
columns[1].metric("Personnes jamais vues", "12")
columns[2].metric("Marches normales signalées", "0 sur 12")
columns[3].metric("Orthèses signalées", "7 sur 12")
explain(
    "Comment lire ces chiffres",
    "Ces tests portent sur 12 personnes absentes de l'entraînement. Le score est nettement plus élevé avec l'orthèse, mais le "
    "seuil est prudent : le modèle ne signale aucune marche normale et laisse passer 5 marches altérées.",
)

if not run_button:
    section("2. Lancer l'analyse")
    explain("Étape suivante", "Choisissez une marche dans la barre latérale, puis cliquez sur Analyser.")
    st.stop()

try:
    if source_choice == "Mon fichier CSV":
        if uploaded_file is None:
            raise ValueError("Ajoutez d'abord un fichier CSV dans la barre latérale.")
        source = uploaded_file
    else:
        condition = WALKS[walk]
        source = DATA_DIR / condition / f"xsens_imu_data_segment_registered_{subject}_{condition}.csv"
    with st.spinner("Analyse en cours..."):
        recording = read_recording(source)
        windows = score_windows(train_classifier(table, excluded_subject=subject), window_features(recording))
except (ValueError, FileNotFoundError) as exc:
    st.error(f"Analyse impossible : {exc}")
    st.stop()

walking = windows[windows["is_walking"]]
impaired_share = walking["is_impaired"].mean()

section("2. Résultat")
if impaired_share > 0.5:
    box, title = "anomaly-box", "Marche altérée"
    detail = "Plus de la moitié des fenêtres ressemblent à une marche avec orthèse."
else:
    box, title = "normal-box", "Aucune altération détectée"
    detail = "Moins de la moitié des fenêtres ressemblent à une marche avec orthèse. Le modèle peut manquer une altération."
st.markdown(
    f'<div class="status-box {box}"><strong>{title}</strong>{detail} Ce résultat n\'est pas un diagnostic médical.</div>',
    unsafe_allow_html=True,
)

columns = st.columns(4)
columns[0].metric("Fenêtres de marche", len(walking))
columns[1].metric("Fenêtres altérées", f"{impaired_share:.0%}".replace("%", " %"))
columns[2].metric("Score médian", f"{walking['score'].median():.2f}".replace(".", ","))
columns[3].metric("Fenêtres ignorées", len(windows) - len(walking))
st.caption(
    f"Source : {uploaded_file.name if uploaded_file else f'{subject.capitalize()}, {walk.lower()}'}. "
    "Les pauses et les transitions sont ignorées."
)

section("3. Graphiques")
plot_scores(walking)
explain("Score", "Entre 0 et 1. Au-dessus de 0,5, en rouge, la fenêtre ressemble davantage à une marche avec orthèse.")
plot_feet(recording, windows)
explain(
    "Mouvement des pieds",
    "Un genou bloqué modifie la rotation des pieds. Les zones rouges sont les fenêtres altérées. "
    "Faites glisser le graphique pour parcourir l'enregistrement.",
)

with st.expander("Détail par fenêtre"):
    st.dataframe(
        walking[["start_s", "end_s", "score", "is_impaired"]].rename(
            columns={"start_s": "Début (s)", "end_s": "Fin (s)", "score": "Score", "is_impaired": "Altérée"}
        ),
        width="stretch",
        hide_index=True,
    )
