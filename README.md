# Impaired Gait Detection

> Tells whether a person walks normally or not, using one motion sensor on each foot.

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

On 12 people the model had never seen, it reaches an average AUC of 0.98 per person (0.5 is chance, 1 is perfect).

Related project: [P2I, connected insoles that record how you walk](https://github.com/lpeyr/p2i) · [Version française](README.fr.md)

| Normal walk | Impaired walk, same person |
|---|---|
| ![Normal walk: no impairment detected, both feet reach similar rotation speeds](docs/normal.png) | ![Impaired walk: 94% of windows flagged, the right foot rotates much more slowly](docs/impaired.png) |

## Dataset credits: GAITEX

I used GAITEX, a public research dataset. Many thanks to its authors for sharing it.

> Spilz, A., Oppel, H., Werner, J., Stucke-Straub, K., Capanni, F. & Munz, M.
> GAITEX: Human motion dataset of impaired gait and rehabilitation exercises using
> inertial and optical sensors. *Scientific Data* **13**, 11 (2025).
> https://doi.org/10.1038/s41597-025-06439-x

Each person was recorded twice, usually for three to four minutes each time:

| Folder | Walk | People in this repo |
|---|---|---:|
| `data/ng` | NG: normal gait | 6 |
| `data/gwo` | GWO: gait with an orthosis, a brace that locks one knee | 6 |

The 12 people used for testing are not stored here. A script downloads them (see [Quick Start](#quick-start)).

## Where the Project Comes From

I worked on [P2I](https://github.com/lpeyr/p2i), a six-person student project that built insoles with motion and force sensors. This repo is the machine learning side. I wanted to know whether the data from an insole could show that something is wrong with the way a person walks.

My first version used the left foot only. I trained an Isolation Forest on normal walking and treated anything unusual as an anomaly. When I tested it on new people, it did no better than chance. So I changed two things: the model now compares **both feet**, and it learns from normal *and* impaired walks. I kept the first version in the repo as a baseline.

## How It Works

```mermaid
flowchart TD
    A["Raw CSV<br/>3D orientation of both feet"] --> B["Movement of each foot<br/>rotation speed + tilt, at 100 Hz"]
    B --> C["Split into windows<br/>2 s long, every 0.5 s"]
    C --> D{"Steady walking?<br/>(energy + rhythm)"}
    D -- no --> E["Skipped<br/>(pause, transition)"]
    D -- yes --> F["Feature extraction<br/>27 per foot"]
    F --> G["Logistic regression<br/>score from 0 to 1"]
    G --> H{"Score above 0.5?"}
    H -- no --> I["Normal window"]
    H -- yes --> J["Impaired window"]
```

A walk is reported as impaired when more than half of its windows are.

### What the Model Looks At

A model cannot read a raw curve directly, so each 2-second window is summed up in 54 numbers, or *features*: 27 for each foot.

| Feature | What it measures |
|---|---|
| `wx`, `wy`, `wz` | how fast the foot rotates around each axis: low, middle and high values, and spread |
| `gx`, `gy`, `gz` | how the foot is tilted: low, middle and high values, and spread |
| `wmag_rms` | how much the foot moves overall |
| `rhythm`, `period` | how regular the steps are, and how long one gait cycle lasts |

## Results

All four models learn from the 6 people in this repo and are tested on the 12 others (7,420 walking windows).

| Model | Learns from | Mean AUC per person (95% CI) | Pooled AUC | Walks flagged: normal | Walks flagged: impaired |
|---|---|---:|---:|---:|---:|
| Isolation Forest, left foot (first version) | normal walks | 0.47 (0.32 to 0.62) | 0.49 | 3 of 12 | 2 of 12 |
| Isolation Forest, left-right difference | normal walks | 0.72 (0.60 to 0.83) | 0.69 | 3 of 12 | 8 of 12 |
| **Logistic regression, both feet (used in the app)** | normal and impaired walks | **0.98 (0.95 to 1.00)** | **0.94** | **0 of 12** | **7 of 12** |
| Logistic regression, without tilt (control) | normal and impaired walks | 0.98 (0.95 to 1.00) | 0.94 | 0 of 12 | 8 of 12 |

Comparing the feet is what got my original model off the ground, and learning from both kinds of walks did the rest. The final model raised no false alarm, but at the default threshold it still missed 5 of the 12 impaired walks.

## Design Decisions

- Each person is used either for training or for testing, never both (windows from the same walk look alike).
- I stopped using yaw, pitch and roll. Yaw mostly tells which way the person is facing, and I only care about how they walk, so [`src/two_feet.py`](src/two_feet.py) works with rotation speed and tilt instead.
- The control model has no foot tilt. I trained it to make sure the main one wasn't just recognizing how the sensors were attached.
- I stuck with logistic regression because 6 people is very little data, and a bigger model could end up memorizing them.
- The app retrains the model without the person you pick (otherwise the demo would look better than it really is).

## Quick Start

Run the app:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Reproduce the results table:

```bash
python src/download_gaitex.py                    # the 12 test people, about 370 MB
python src/evaluate.py --test-dir data/external  # train on the 6, test on the 12
```

Without `--test-dir`, `evaluate.py` tests on the 6 people in the repo, leaving one out each time.

### Use Your Own Recording

The app accepts a CSV file with at least 40 readings per second and:

- a time column in seconds, named `time [s]`, `time_s` or `time`;
- the orientation of both feet as quaternions: `XSens_Foot_Left_QX/QY/QZ/QW` and `XSens_Foot_Right_QX/QY/QZ/QW`.

## Project Structure

```text
gait-ml/
|-- app/
|   `-- streamlit_app.py      # web app
|-- src/
|   |-- two_feet.py           # reads recordings and computes the features
|   |-- classifier.py         # trains the model and scores windows
|   |-- evaluate.py           # compares the four models on new people
|   |-- download_gaitex.py    # downloads the 12 test people
|   `-- ...                   # first version (left foot)
|-- data/
|   |-- ng/                   # normal walks
|   |-- gwo/                  # impaired walks
|   |-- processed/            # precomputed features
|   `-- sample/               # synthetic walks for the first version
|-- artifacts/                # saved model of the first version
|-- docs/                     # README images
`-- requirements.txt
```

The [French README](README.fr.md) explains the first version and Isolation Forests in more detail.

## Known Limitations

- The impairment is simulated: healthy volunteers walked with a locked knee. I have not tested other impairments or real gait disorders.
- The threshold is the same for everyone. Adjusting it to each person could catch some of the impaired walks it misses.
- I have not tested the model on recordings from the P2I insoles yet.
- This is a student project, not a medical device. Its result is not a diagnosis.

## License

MIT. See [LICENSE](LICENSE).
