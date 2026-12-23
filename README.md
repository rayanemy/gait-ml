# Détection d'anomalies de marche

Objectif :  montrer, avec nos connaissances (Python, traitement du signal, machine learning), que des centrales inertielles (IMU) placées sur les pieds permettent de repérer une marche qui s'écarte de la marche normale de référence.

> En relation avec : [P2I](https://github.com/lpeyr/p2i)

## Crédits : jeu de données GAITEX

Les données de marche utilisées dans ce projet proviennent du jeu de données public
GAITEX, mis à disposition par ses auteurs. Tous nos remerciements à eux.

> Spilz, A., Oppel, H., Werner, J., Stucke-Straub, K., Capanni, F. & Munz, M.
> GAITEX: Human motion dataset of impaired gait and rehabilitation exercises using
> inertial and optical sensors. *Scientific Data* **13**, 11 (2025).
> https://doi.org/10.1038/s41597-025-06439-x


## D'où vient le projet

On est partis d'un jeu de données réel d'IMU Xsens (capteur du pied gauche). Deux
situations sont enregistrées : `data/ng/` = marche normale, `data/gwo/` = marche avec orthèse. Plutôt que d'apprendre à reconnaître chaque pathologie (on n'a pas assez d'exemples « anormaux »), on a choisi une approche non supervisée : le modèle n'apprend que ce qu'est une marche *normale*, et tout ce qui s'en éloigne est signalé comme anomalie.

## Le pipeline en un schéma

```mermaid
flowchart TD
    A["CSV IMU brut<br/>quaternions Xsens pied gauche"] --> B["Prétraitement<br/>quaternion → yaw/pitch/roll<br/>rééchantillonnage 50 Hz + lissage"]
    B --> C["Découpage en fenêtres<br/>2 s, pas de 0,5 s"]
    C --> D["Extraction des features<br/>par fenêtre"]
    D --> E{"Fenêtre périodique ?<br/>(amplitude + autocorrélation)"}
    E -- non --> F["Ignorée<br/>(pause, transition, pose du capteur)"]
    E -- oui --> G["Isolation Forest<br/>entraînée sur la marche normale NG"]
    G --> H{"score &le; seuil ?"}
    H -- oui --> I["Marche normale"]
    H -- non --> J["Anomalie vs GAITEX"]
```

On ne score que les fenêtres qui « ressemblent » à de la marche rythmique : une pause, une transition ou la pose du capteur ne sont pas comptées comme des anomalies.

## Résultats

Les modèles sont entraînés sur les 6 personnes du dépôt, puis testés sur 12 autres personnes de
GAITEX qu'ils n'ont jamais vues (7 420 fenêtres de marche). L'AUC mesure la capacité à distinguer la marche avec
orthèse de la marche normale : 0,5 correspond au hasard, 1 à une séparation parfaite.

| Modèle | Apprend sur | AUC moyenne par personne (IC 95 %) | AUC globale |
|---|---|---|---|
| Isolation Forest, pied gauche (application) | marche normale | 0,47 (0,32 à 0,62) | 0,49 |
| Isolation Forest, asymétrie gauche/droite | marche normale | 0,72 (0,60 à 0,83) | 0,69 |
| **Régression logistique, deux pieds** | marche normale et avec orthèse | **0,98 (0,95 à 1,00)** | **0,94** |
| Régression logistique, sans inclinaison (contrôle) | marche normale et avec orthèse | 0,98 (0,95 à 1,00) | 0,94 |

- **Pourquoi deux pieds ?** L'orthèse bloque un genou : les deux pieds ne bougent plus de la même façon.
- **Pourquoi pas yaw/pitch/roll ?** Le yaw dépend de la direction de marche. `src/two_feet.py` recalcule
  la vitesse angulaire et l'inclinaison dans le repère de chaque pied, comme le ferait un gyroscope.
- **Pourquoi un contrôle ?** Sans l'inclinaison, le score ne change pas : le modèle ne se contente
  pas de reconnaître la façon dont les capteurs ont été fixés.

**Limites.** La marche altérée est simulée par des volontaires sains portant une orthèse de genou.
Le seuil de décision n'est pas calibré par personne, et l'application Streamlit utilise encore le modèle du pied gauche.

```bash
python src/evaluate.py                          # 6 personnes du dépôt, une exclue à tour de rôle
python src/download_gaitex.py                   # 12 autres personnes (~370 Mo)
python src/evaluate.py --test-dir data/external # tableau ci-dessus
```

## C'est quoi une *feature* ?

Une feature (ou *caractéristique*) est un nombre qui résume une propriété utile du signal. Un algorithme de ML ne sait pas lire directement une courbe d'angle de 1 000 points ; on lui fournit donc, pour chaque fenêtre de 2 secondes et chaque axe (yaw, pitch, roll), des résumés statistiques et de forme :

| Feature | Ce qu'elle mesure |
|---|---|
| `mean`, `std`, `min`, `max` | niveau et dispersion de l'angle |
| `amplitude` | écart max − min (ampleur du mouvement) |
| `rms` | énergie du signal |
| `velocity_std` | régularité de la vitesse angulaire |
| `periodicity`, `period_s` | à quel point le mouvement est rythmé (autocorrélation) et la durée d'un cycle |
| `yaw_pitch_corr`, … | corrélation entre deux axes (coordination du pied) |

Une marche anormale (pronation, marche sur les pointes…) modifie ces valeurs, et c'est exactement ce que le modèle apprend à repérer.

## C'est quoi une *Isolation Forest* ?

L'**Isolation Forest** est un modèle de détection d'anomalies. L'idée est intuitive : un point anormal est facile à isoler.

L'algorithme construit beaucoup d'arbres (`n_estimators=300`). Pour chaque arbre, il choisit au hasard une feature et un seuil, coupe les données en deux, et recommence
jusqu'à isoler chaque point. Un point « normal », noyé dans la masse, demande
beaucoup de découpes avant d'être isolé. Un point atypique, à l'écart des autres,
est isolé en très peu de découpes.

```mermaid
flowchart TD
    R["Toutes les fenêtres"] --> S1{"coupe aléatoire #1"}
    S1 --> S2{"coupe #2"}
    S2 --> S3{"coupe #3"}
    S3 --> N["Point NORMAL<br/>isolé après beaucoup de coupes<br/>→ score bas"]
    R --> T1{"coupe aléatoire"}
    T1 --> A["Point ANORMAL<br/>isolé en 1-2 coupes<br/>→ score élevé"]
```

Le **score d'anomalie** = profondeur moyenne d'isolement sur tous les arbres. Plus c'est
court, plus c'est suspect. Avantage clé pour nous : on n'a besoin que d'exemples
normaux pour l'entraîner (ici uniquement `data/ng/`). Avant l'arbre, un
`StandardScaler` met toutes les features à la même échelle.

## Installation

```bash
pip install -r requirements.txt
```

## Commandes

```bash
# 1. Préparer les CSV NG et GWO
python src/prepare_data.py

# 2. (option) Générer des marches synthétiques de démo (pronation, supination…)
python src/generate_sample_data.py

# 3. Entraîner Isolation Forest sur la marche normale
python src/model.py --train

# 4. Scorer un fichier en ligne de commande
python src/scoring.py --model artifacts/model.joblib \
    --input data/processed/gaitex_test_gwo_left_foot.csv \
    --output artifacts/scores.csv

# 5. Lancer l'interface
streamlit run app/streamlit_app.py
```

## Format CSV accepté

L'application accepte soit :

- des angles déjà calculés : `time_s,yaw,pitch,roll` ;
- les quaternions Xsens de la semelle gauche `XSens_Foot_Left_QX/QY/QZ/QW` (+ une
  colonne de temps), convertis automatiquement en angles.

## Avertissement

Le score indique un écart par rapport à la norme GAITEX. Ce n'est pas un
diagnostic médical et le modèle ne classe pas le type précis d'anomalie : il dit
seulement « cette fenêtre de marche ressemble, ou non, à une marche normale ».
