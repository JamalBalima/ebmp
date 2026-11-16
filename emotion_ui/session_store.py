"""Application services behind the API (Phase 3 component diagram):

- Session (Session and Mood Manager): mood, Static/Dynamic modes with 3-scan agreement, history.
- FeedbackService: ratings (UC-N7/N15) and corrections stored as labels (UC-N5).
- PrivacyManager: consent and Clear Image Data (UC-N10).
- FeedbackStore: the opt-in corrections file (label and scores only, never images).
"""
import json
import os
import threading
import time
import uuid
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_FILE = os.path.join(HERE, "feedback", "corrections.jsonl")
AGREE_SCANS = 3  # Dynamic mode switches only after this many agreeing scans


class Session:
    """Session and Mood Manager state for one listener."""

    def __init__(self):
        self.id = uuid.uuid4().hex
        self.mode = "static"
        self.current = None  # confirmed category
        self.refinement = None
        self.history = deque(maxlen=12)
        self.pending = deque(maxlen=AGREE_SCANS)
        self.ratings = {}  # song_id -> {category: score}
        self.played = deque(maxlen=5)
        self.consent_labels = False
        self.failures = 0
        self.last_result = None

    def record_reading(self, result):
        """Adds a model reading; returns True if the confirmed mood changed."""
        self.last_result = result
        cat = result["category"]
        self.history.append({"t": time.strftime("%H:%M:%S"), "category": cat, "top": result["top"],
                             "confidence": result["confidence"], "source": "model",
                             "not_sure": result["not_sure"]})
        if result["not_sure"]:
            return False
        if self.mode == "static" or self.current is None:
            changed = cat != self.current
            self.current, self.refinement = cat, None
            return changed
        self.pending.append(cat)  # dynamic: hysteresis
        if len(self.pending) == AGREE_SCANS and len(set(self.pending)) == 1 and cat != self.current:
            self.current, self.refinement = cat, None
            return True
        return False

    def set_mood(self, category, refinement):
        self.current, self.refinement = category, refinement
        self.pending.clear()
        self.history.append({"t": time.strftime("%H:%M:%S"), "category": category,
                             "refinement": refinement, "source": "you"})

    def state(self):
        return {"mode": self.mode, "current": self.current, "refinement": self.refinement,
                "history": list(self.history), "consent_labels": self.consent_labels,
                "agree_needed": AGREE_SCANS, "agreeing": len(self.pending)}


class FeedbackStore:
    def __init__(self, path=FEEDBACK_FILE):
        self.path = path
        self._lock = threading.Lock()

    def append(self, record):
        with self._lock:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def delete_session(self, session_id):
        with self._lock:
            if not os.path.exists(self.path):
                return 0
            with open(self.path, encoding="utf-8") as f:
                lines = f.readlines()
            keep = [l for l in lines if json.loads(l).get("session") != session_id]
            with open(self.path, "w", encoding="utf-8") as f:
                f.writelines(keep)
            return len(lines) - len(keep)


class FeedbackService:
    def __init__(self, store):
        self.store = store

    def rate(self, sess, song_id, useful):
        """UC-N15: update this listener's score for the song under the current mood."""
        cat = sess.current or "neutral"
        d = sess.ratings.setdefault(str(song_id), {})
        d[cat] = d.get(cat, 0) + (1 if useful else -1)

    def correct(self, sess, category, refinement):
        """UC-N4/N5: change the mood now; keep the label only with consent. Returns True if stored."""
        model_result = sess.last_result
        sess.set_mood(category, refinement)
        if sess.consent_labels and model_result:
            self.store.append({"session": sess.id, "time": time.time(), "label": category,
                               "refinement": refinement, "model_top": model_result.get("top"),
                               "probabilities": model_result.get("probabilities")})
            return True
        return False


class PrivacyManager:
    def __init__(self, store):
        self.store = store

    def set_consent(self, sess, consent):
        sess.consent_labels = bool(consent)

    def clear(self, sess):
        """Clear Image Data: forget readings and corrections; delete this session's stored labels."""
        sess.history.clear(); sess.pending.clear()
        sess.current, sess.refinement, sess.last_result = None, None, None
        return self.store.delete_session(sess.id)


class SessionStore:
    def __init__(self):
        self._s = {}
        self._lock = threading.Lock()

    def get(self, sid):
        with self._lock:
            if sid not in self._s:
                s = Session()
                self._s[s.id] = s
                return s
            return self._s[sid]
