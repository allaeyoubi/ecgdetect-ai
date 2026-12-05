# ECGDetect-AI (ARC'26)

12-lead ECG classification on **PTB-XL 1.0.3** for the ARC'26 ECGDetect-AI challenge:

- **Track A** – 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP), multi-label probabilities, scored by macro AUROC.
- **Track B** – 5 rhythms (SR, AFIB, STACH, SBRAD, SARRH), scored by macro F1 with per-class thresholds.

The leaderboard predictions come from laptop models (PyTorch + scikit-learn, CPU only).
The same two tasks also run on an **ESP32-S3** microcontroller with int8 models built in Edge Impulse (demo).

## Results on the validation fold (fold 9, 2,183 ECGs)

| Model | Track A macro AUROC | Track B macro F1 |
|---|---|---|
| 1D CNN, two heads (baseline) | 0.933 | 0.711 |
| Ensemble of 3 larger CNNs | **0.937** | 0.707 |
| CNN + beat-gap (RR) model blend | – | **0.821 – 0.826** |
| Edge Impulse int8 CNN, measured on the ESP32-S3 (200 ECGs) | 0.887 | – |

Fold 10 is used once, for the final report. Its labels never tune anything.

## Use the trained model (no training needed)

1. Follow **Setup** below (install, download PTB-XL, run `src/data.py`).
2. Download `ecgdetect-ai-models-v1.0.zip` from the [Releases page](https://github.com/allaeyoubi/ecgdetect-ai/releases)
   and unzip it into the project so that you have a `models/` folder (7.4 MB: 3 CNNs in float16 + 5 RR models).
3. Run:

```bash
uv run python src/predict.py --ids 1 3835                  # PTB-XL ECGs by ecg_id, printed on screen
uv run python src/predict.py --wfdb path/to/record         # any 12-lead WFDB record (100 or 500 Hz)
uv run python src/predict.py --ids-file test_list.csv --out-a trackA.csv --out-b trackB.csv   # submission CSVs
uv run python src/predict.py --fold 9                      # whole validation fold + its score
```

Example output:

```
ECG 3835
  Diagnosis (Track A): CD 0.95 · MI 0.39 · STTC 0.15 · HYP 0.03 · NORM 0.00
  Rhythm    (Track B): AFIB 0.94 · SARRH 0.06 · SR 0.03 · SBRAD 0.00 · STACH 0.00
  Rhythm found: atrial fibrillation
  Diagnoses above 0.5: conduction disturbance
```

Track B probabilities are shifted so that **0.5 = the per-rhythm threshold chosen on fold 9** (the order of ECGs does not
change). `--fold 9` reproduces Track A macro AUROC 0.937 and Track B macro F1 0.822 from the packaged models.

> Research and competition use only. This model is **not a medical device** and must not be used to diagnose patients.

## How it works

1. **1D CNN** (`src/train_baseline.py`): 4 conv blocks (two 1D convolutions each, kernel 7, batch norm, ReLU),
   global average pooling, two linear heads (5 Track A + 5 Track B sigmoids). Trained on random 2.5 s crops;
   at test time 7 overlapping windows are averaged.
2. **Seed ensemble** (`src/ensemble.py`): average of several CNNs trained with different seeds.
3. **Beat-gap (RR) model** (`src/rr_model.py`): R-peak detection on all 12 leads, 25 rhythm features over the
   full 10 s (rate, SDNN, RMSSD, pNN50, autocorrelation, P-wave consistency, ...), one gradient-boosting model per rhythm.
4. **Blend** for Track B: `p = (1 - w) * p_CNN + w * p_RR`, with `w` and the threshold chosen per rhythm on fold 9.

## Data rules followed

- Train on folds 1–8, choose epochs / weights / thresholds on fold 9, fold 10 read once for the final score.
- Input is the ECG waveform only (100 Hz, mV). No age, sex, patient id or report text.
- No external data and no pretrained models.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.12. CPU only; no GPU needed.

```bash
uv sync
```

Download `ptbxl-1.0.3.zip` from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) into `data/raw/`, then:

```bash
uv run python src/data.py          # extracts 100 Hz records, builds labels -> data/processed/
```

> On Windows, if the project path is long, set `UV_PROJECT_ENVIRONMENT` to a short folder
> (for example `C:\venvs\ecgdetect-ai`) before `uv sync`, to stay under the 260-character path limit.

## Reproduce the numbers

| Step | Command | Time on a laptop CPU |
|---|---|---|
| Baseline CNN | `uv run python src/train_baseline.py --epochs 25 --out outputs/baseline` | ~13 min |
| Larger CNNs | `uv run python src/train_baseline.py --epochs 25 --width 48 --seed 0 --out outputs/b2/w48_s0` (seeds 0, 1, 2) | ~10–12 min each |
| Ensemble | `uv run python src/ensemble.py --runs outputs/b2/w48_s0 outputs/b2/w48_s1 outputs/b2/w48_s2 --out outputs/b2/ensemble3` | seconds |
| RR model + blend | `uv run python src/rr_model.py --cnn outputs/b2/ensemble3 --out outputs/b2/rr_ensemble3` | ~2 min |

| Save the RR models + package everything | `uv run python src/rr_model.py --cnn outputs/b2/ensemble3 --out outputs/final --save` then `uv run python src/export_models.py --cnn-runs outputs/b2/w48_s0 outputs/b2/w48_s1 outputs/b2/w48_s2 --rr outputs/final --out models` | ~2 min |

Each step prints its fold-9 scores and saves them in `metrics.json` inside its output folder.
The submission CSVs are written by `src/predict.py --ids-file <official test list> --out-a ... --out-b ...`.

## ESP32-S3 demo (optional)

The Edge Impulse models were trained in the Edge Impulse cloud (folds 1–8 training, fold 9 testing) and exported as
int8 Arduino libraries. They are used only for the on-device demo, not for the leaderboard.

| | Track A | Track B |
|---|---|---|
| Firmware | `firmware/ecg_replay_a/` | `firmware/ecg_replay_b/` |
| Model input | 1000 × 12 at 100 Hz, 17 label-combination classes | 500 × 12 at 50 Hz, 6 classes |
| Time per ECG on the board | 58 ms | 23 ms |
| Agreement with Edge Impulse (200 ECGs) | 196 / 200 same top class | 191 / 200 same top class |

Board: ESP32-S3-WROOM-1 N16R8, Arduino ESP32 core 3.3.10. The laptop replays PTB-XL ECGs over USB serial:

```bash
uv run python src/esp32_test.py --n 20                 # 20 fold-9 ECGs, mixed classes
uv run python src/esp32_test.py --n 200 --random       # 200 ECGs, natural class mix
```

Other Edge Impulse scripts: `src/ei_upload.py` (upload), `src/ei_pipeline.py` (build and train),
`src/ei_eval.py` (score), `src/ei_deploy.py` (export the Arduino library). They need an Edge Impulse API key
in the environment variables `EI_API_KEY_TRACKA` / `EI_API_KEY_TRACKB`.

## Repository layout

```
src/        data loading, models, training, evaluation, Edge Impulse and ESP32 scripts
firmware/   ESP32-S3 replay sketches (one per track)
docs/       visual guide
data/       PTB-XL (not committed)
outputs/    models, logs, results (not committed)
```

## Declarations

- **Dataset:** PTB-XL 1.0.3 (Wagner et al., PhysioNet, CC BY 4.0). Label mapping follows PhysioNet's example script.
- **Edge Impulse:** used to train, quantise and export the embedded models for the ESP32 demo.
- **Claude (Anthropic):** AI assistant used to help write code and documentation. The team checked all content.
