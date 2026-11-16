# Emotion based music player
This is a project using machine learning for detecting emotions based on the expression of the users. The interface is made up of HTML, CSS and JS, and the main code is of Python.


This code is developed in Ubuntu Linux, with eel , opencv and Python downloaded.  
For running the code in Windows or Mac, certain path changes are required.


Please make sure you have the following in your machine...

Note: I have downloaded python using Anaconda.

Python version: 3.6.5 (Try to download all python modules)(Important modules: glob, os, numpy, random, argparse, time)
Eel version: 0.9.10 (download link: https://github.com/ChrisKnott/Eel)
Opencv version: 3.4.3 (Full opencv module. Fisherface module is must)
Chrome browser is needed (eel library is specifically designed for chrome)

Download all the files in a folder. Open terminal in the same folder. 

Type the command 'python capture.py' in terminal. 

A window will open in chrome browser having the interface of the player. Select emotion mode from the right bottom corner. This will start the webcam. Face will be scanned in the ending of the currently playing song. You can manually move the song controller near the end to start the function. 

When emotion is detected, you can see the name of the emotion in the terminal open.

Refer to READIT.odt for more info.


---

## Expression Analysis page (CSCE 5214 Phase 4, Group 3)

This fork adds an Expression Analysis and Music Recommendation page to the existing Flask app (`app.py`). The page shows the detected face, a confidence score for each of the 7 emotions, and says "Not sure" when the model is uncertain. You can correct the emotion and refine it (for example sadness → lonely). Each recommended song comes with the reason it was picked, and you can rate it. The page also has Static/Dynamic mood modes, a mood history strip, and Clear Image Data. The original pages and routes are unchanged.

### Run (Windows, from the project folder)

Clone the repository
```git clone https://github.com/ammchavez-netizen/ebmp```

Create a virtual environment
```python -m venv .venv```

Activate the virtual environment
```.venv\Scripts\Activate```

Install the requirements

```python.exe -m pip install --upgrade pip```
```pip install -r requirements-ui.txt```

To run the original UI
```python run_ui.py```

To go straight to the Expression Analysis Page.
```python run_analysis.py```


This starts the app and opens http://127.0.0.1:5000/analyze in your browser. The original home page is still at http://127.0.0.1:5000/ and has an EXPRESSION ANALYSIS link. `run_ui.py` starts the same app without opening a browser.

- `final_model.h5` needs Keras 2. With TensorFlow 2.16 or newer (for example 2.21), `tf-keras` must be installed (it is listed in `requirements-ui.txt`); with TensorFlow 2.8, Keras 2 is built in and `tf-keras` must not be installed.
- Use OpenCV 4.x (`opencv-python<5`): OpenCV 5 removed the Haar `CascadeClassifier` from the main package.
- If you set up a new environment, run `pip install -r requirements-ui.txt`. With TensorFlow 2.16 or newer, also run `pip install tf-keras`.
- If `pip` or `activate` fails with "Unable to create process", the environment was moved from another folder. Call its `python.exe` directly as shown above, or recreate the environment.

### What was added

| Path | Purpose |
| --- | --- |
| `run_analysis.py` | Starts the app and opens the Expression Analysis page |
| `run_ui.py` | Starts the app (localhost only, debug off) without opening a browser |
| `emotion_ui/` | New Flask blueprint: page, JSON API, inference service, recommender, session and feedback services, health monitor |
| `emotion_ui/models/face_detection_yunet_2023mar.onnx` | YuNet CNN face detector (MIT licence, from OpenCV Zoo); the Haar cascade is the fallback |
| `emotion_ui/model_card.json` | Label order (alphabetical, as trained; the model is refused if it does not match), temperature, "Not sure" threshold (0.55), face detector, 2 s scan timeout, drift rule |
| `emotion_ui/song_catalog.json` | Key, mode, tempo and energy of the songs in `WD_INNOVATIVE/songs` |
| `emotion_ui/build_catalog.py` | Rebuilds the catalog after adding songs: `python -m emotion_ui.build_catalog` (needs librosa) |
| `requirements-ui.txt` | Dependencies for the new page |
| `docs/phase4/` | Communication diagrams and screenshots |
| `templates/index1.html` | One added link: EXPRESSION ANALYSIS |

### API

| Endpoint | Purpose |
| --- | --- |
| `GET /analyze` | The page |
| `POST /api/detect` | Analyze 1–10 frames (data URLs) in one batch; returns probabilities, top emotion, confidence, `not_sure`, face box. One scan at a time: a second request gets `429 busy`; a scan over 2 s returns `504 timeout`. `/api/detect_emotion` is an alias |
| `POST /api/recommend` | Song for the current or given category, with a reason |
| `POST /api/correct` | Set the category and refinement; stores the label only with consent |
| `POST /api/feedback` | "Was this recommendation useful?" |
| `POST /api/settings` | Mood mode (static/dynamic) and label consent |
| `POST /api/consent` | Label consent only |
| `POST /api/heartbeat` | Camera state reported by the page (on, off, denied) |
| `POST /api/clear` | Clear Image Data: forget readings and delete this session's stored labels |
| `GET /api/health` | Model and detector status, camera state, scan counts, 95th-percentile latency, confidence distribution, per-class correction rate, drift flag, alerts |

### Privacy

- Webcam frames stay in memory and are never written to disk.
- If you tick the consent box, corrections are saved to `emotion_ui/feedback/corrections.jsonl`. Only the label and scores are saved, never the image.
- `emotion_ui/logs/events.jsonl` records request ids, timings, confidences, corrections and errors, never images.
- The app listens on localhost only.

### Known limitations

- The model is overconfident; a mirrored copy of the same photo flips "sad" to "neutral", both at over 99% confidence.
- The temperature stays at 1.0 until it is fitted on a validation set.
- The 13-song library is mostly upbeat pop, so mood matching is coarse.
