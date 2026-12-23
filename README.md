# Impaired-gait detection from two motion sensors

[Version française](README.fr.md)

This project detects whether a person's gait is normal or impaired, using one motion sensor on each foot.
On **12 people the model had never seen**, it reaches an **average AUC of 0.98 per person** (0.5 is chance, 1 is perfect).
The impaired walks were recorded with a brace locking one knee.

![The app flags an impaired walk: one foot rotates much more than the other](docs/app.png)

## Try it

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Pick a person and a type of walk, or upload your own recording. The model is retrained without the person you pick, so the
demo never scores someone it learned from.

## How it works

```mermaid
flowchart LR
    A["3D orientation<br/>of both feet"] --> B["Rotation speed and tilt<br/>of each foot, 100 Hz"]
    B --> C["2 s windows,<br/>every 0.5 s"]
    C --> D{"Steady<br/>walking?"}
    D -- no --> E["Skipped"]
    D -- yes --> F["54 features"]
    F --> G["Logistic<br/>regression"]
    G --> H["Normal or<br/>impaired"]
```

- **Two feet instead of one.** An impairment on one side, such as a locked knee, makes the feet move differently.
- **Rotation speed and tilt instead of yaw, pitch and roll.** Yaw depends on which way the person is walking, which says
  nothing about how they walk. [`src/two_feet.py`](src/two_feet.py) computes signals that do not depend on direction, like a
  gyroscope would.

## Results

The models learn from the 6 people in this repo and are tested on 12 others from the same dataset (7,420 walking windows).

| Model | Learns from | Mean AUC per person (95% CI) | Pooled AUC | Walks flagged (normal / impaired) |
|---|---|---|---|---|
| Isolation Forest, left foot (first version) | normal walking | 0.47 (0.32 to 0.62) | 0.49 | 3/12 and 2/12 |
| Isolation Forest, left-right difference | normal walking | 0.72 (0.60 to 0.83) | 0.69 | 3/12 and 8/12 |
| **Logistic regression, both feet (used in the app)** | normal and impaired walking | **0.98 (0.95 to 1.00)** | **0.94** | **0/12 and 7/12** |
| Logistic regression without tilt (control) | normal and impaired walking | 0.98 (0.95 to 1.00) | 0.94 | 0/12 and 8/12 |

A walk is flagged when more than half of its windows score above 0.5.

**Why a control?** A model could cheat by recognizing how the sensors were attached. Removing foot tilt does not lower the
score, so the model relies on movement.

### Limitations

- The impairment is simulated: healthy volunteers wore a knee brace. The model has not been tested on other impairments or
  real gait disorders, and it is not a medical device.
- The threshold is not tuned per person. The model flags no normal walk, but it misses 5 of the 12 impaired walks.

### Reproduce the table

```bash
python src/download_gaitex.py                    # the 12 test people (~370 MB)
python src/evaluate.py --test-dir data/external  # train on the 6, test on the 12
```

`python src/evaluate.py` alone tests on the 6 people in the repo, leaving one out each time.

## Use your own recording

The app accepts a CSV with at least 40 readings per second and these columns:

- a time column in seconds: `time [s]`, `time_s` or `time`;
- the orientation of both feet as quaternions: `XSens_Foot_Left_QX/QY/QZ/QW` and `XSens_Foot_Right_QX/QY/QZ/QW`.

## Project structure

| Path | Role |
|---|---|
| `app/streamlit_app.py` | web app |
| `src/two_feet.py` | reads recordings and computes the features |
| `src/classifier.py` | trains the model and scores recordings |
| `src/evaluate.py` | compares the four models on unseen people |
| `src/download_gaitex.py` | downloads the 12 test people |
| `data/ng`, `data/gwo` | normal walking and walking with a knee brace, 6 people |

The other files in `src/` belong to the first version, which used the left foot only. It is kept as a baseline, and the
[French README](README.fr.md) explains it in detail.

## Background and credits

This project grew out of [connected insoles](https://github.com/lpeyr/p2i) that record how a person walks. The model is
trained on GAITEX, a public research dataset:

> Spilz, A., Oppel, H., Werner, J., Stucke-Straub, K., Capanni, F. & Munz, M.
> GAITEX: Human motion dataset of impaired gait and rehabilitation exercises using
> inertial and optical sensors. *Scientific Data* **13**, 11 (2025).
> https://doi.org/10.1038/s41597-025-06439-x
