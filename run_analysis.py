"""Open the Expression Analysis page directly (CSCE 5214 Phase 4, Group 3).

    python run_analysis.py

Starts the same integrated app as run_ui.py (the existing Flask app in app.py
plus the emotion_ui routes, model loaded once, localhost only, debug off) and
opens the browser straight at /analyze instead of the original home page.
The original pages are still available at http://127.0.0.1:5000/ .
"""
import threading
import webbrowser

from app import app
from emotion_ui import create_blueprint

HOST, PORT = "127.0.0.1", 5000
URL = "http://%s:%d/analyze" % (HOST, PORT)

app.register_blueprint(create_blueprint())  # loads the model before the server starts

if __name__ == "__main__":
    print("Expression Analysis page: " + URL)
    threading.Timer(1.5, lambda: webbrowser.open(URL)).start()  # after the server is listening
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
