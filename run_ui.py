"""Start the Emotion-Based Music Player with the Phase 4 Expression Analysis page.

    python run_ui.py      then open http://localhost:5000/analyze

Reuses the existing Flask app in app.py (its pages still work) and adds the new page.
"""
from app import app
from emotion_ui import create_blueprint

app.register_blueprint(create_blueprint())

if __name__ == "__main__":
    # localhost only and debug off (QA6)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
