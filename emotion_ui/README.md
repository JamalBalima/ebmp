# Expression Analysis page (CSCE 5214 Phase 4, Group 3)

Implements the Phase 2 UI extension on top of the existing Flask app (`app.py`).

## Run

```
# in the TensorFlow 2.8 environment that loads final_model.h5
.venv-keras28\Scripts\activate
pip install -r requirements-ui.txt
python run_analysis.py   # opens the Expression Analysis page in your browser
```

`run_analysis.py` opens http://localhost:5000/analyze directly. `run_ui.py` starts the same app without opening a browser; the original home page links to the new page as EXPRESSION ANALYSIS.
If `pip` fails with "Unable to create process", the venv was moved: use `.\.venv-keras28\Scripts\python.exe run_analysis.py`.
With TensorFlow 2.16 or newer, also `pip install tf-keras`; the loader falls back to it automatically.

## Use cases implemented

| Use case | Where |
| --- | --- |
| UC-N1 Analyze expression (upload or webcam, 10 frames at 5/s, one batch) | Image Input card, `POST /api/detect` (alias `/api/detect_emotion`) |
| UC-N2 Detect and align face (YuNet CNN with eye landmarks; Haar fallback) | `YuNetDetector`, `HaarDetector` |
| UC-N3 "Not sure" below 55% confidence, top-2 choices | Analysis card |
| UC-N4/N5 Select Another Category + refinement; label kept only with consent | picker, `POST /api/correct` |
| UC-N6 Explained recommendation (key, mode, tempo, energy) | Music card, `POST /api/recommend` |
| UC-N7/N15 Was this useful? updates the listener's song score | `POST /api/feedback` |
| UC-N8 Static / Dynamic mode (rescan every 30 s, switch after 3 agreeing scans) | Mood card, `POST /api/settings` |
| UC-N9 Mood history strip | Mood card |
| UC-N10 Consent + Clear Image Data | `POST /api/consent`, `POST /api/clear` |
| UC-N13 Health, drift and logs (API level) | `GET /api/health`, `logs/events.jsonl` |
| UC-N16 Extract key, mode and tempo | `python -m emotion_ui.build_catalog` |

One scan runs at a time: a second request gets `429 busy` at once, and a scan over 2 s returns `504 timeout`. `GET /api/health` reports model and detector status, camera state, 95th-percentile latency, confidence distribution, per-class correction rate and a drift flag (correction rate over 40% with at least 10 readings); 3 failures in a row pause Emotion mode and raise an alert.

## Files

- `emotion_service.py` – loads the model once and refuses it if the label map does not match its outputs; decode → detect and align (YuNet, Haar fallback) → preprocess (grey → 3 channels, /255, as in training) → one batched predict → temperature calibration → frame averaging → "Not sure" gate.
- `model_card.json` – label order (alphabetical, as trained; app.py swaps sad/neutral), temperature, threshold.
- `recommender.py` + `song_catalog.json` – songs from `WD_INNOVATIVE/songs` with librosa features; rebuild with `python -m emotion_ui.build_catalog`.
- `session_store.py` – Session and Mood Manager (history, Dynamic-mode hysteresis), Feedback Service (ratings, labels), Privacy Manager (consent, Clear), Feedback Store.
- `health.py` – Health Monitor and the image-free event log `logs/events.jsonl`.
- `models/face_detection_yunet_2023mar.onnx` – YuNet face detector (MIT licence, OpenCV Zoo).
- `templates/analyze.html`, `static/analyze.css`, `static/analyze.js` – the page.

Frames stay in memory and are never written to disk. Corrections go to `emotion_ui/feedback/corrections.jsonl` (label and scores only) when the listener opts in.

Known limits: the temperature is 1.0 until it is fitted on a validation set; the model is overconfident (a mirrored photo flips "sad" to "neutral", both above 99%); the 13-song library is mostly upbeat pop, so mood matching is coarse; retraining (N12/N14) is not built.
