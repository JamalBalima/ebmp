"""Health Monitor (UC-N13): service health, model-quality signals and an image-free event log.

Every event is appended to logs/events.jsonl (ids, timings, confidences, corrections, errors;
never images) and folded into the statistics that /api/health reports, including a drift flag
when listeners correct one predicted class too often.
"""
import json
import os
import threading
import time
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(HERE, "logs", "events.jsonl")
CONF_BINS = [0.2, 0.4, 0.6, 0.8, 1.01]


class HealthMonitor:
    def __init__(self, monitoring=None, log_path=LOG_FILE):
        m = monitoring or {}
        self.min_n = int(m.get("drift_min_readings", 10))
        self.drift_rate = float(m.get("drift_correction_rate", 0.4))
        self.lat = deque(maxlen=int(m.get("latency_window", 50)))
        self.log_path = log_path
        self._lock = threading.Lock()
        self.started = time.time()
        self.model_loaded, self.model_error, self.detector = False, None, None
        self.camera = {"state": "unknown", "time": None}
        self.scans = self.failures = self.no_face = self.not_sure = self.busy = 0
        self.conf_hist = [0] * len(CONF_BINS)
        self.predicted, self.corrected = Counter(), Counter()
        self.alerts = deque(maxlen=20)

    def _write(self, rec):
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass  # logging must never break the app

    def log(self, event, **fields):
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event}
        rec.update(fields)
        with self._lock:
            self._write(rec)
            if event == "scan":
                self.scans += 1
                self.lat.append(fields.get("latency_ms", 0))
                c = fields.get("confidence", 0)
                self.conf_hist[next(i for i, b in enumerate(CONF_BINS) if c < b)] += 1
                self.predicted[fields.get("top")] += 1
                self.not_sure += bool(fields.get("not_sure"))
            elif event == "no_face":
                self.no_face += 1
            elif event == "correction" and fields.get("model_top") and fields.get("changed"):
                self.corrected[fields["model_top"]] += 1  # listener disagreed with this class
            elif event == "error":
                self.failures += 1
            elif event == "busy":
                self.busy += 1

    def alert(self, code, request_id):
        a = {"time": time.strftime("%H:%M:%S"), "code": code, "request_id": request_id}
        with self._lock:
            self.alerts.append(a)
        self.log("alert", **a)

    def heartbeat(self, camera_state):
        with self._lock:
            self.camera = {"state": camera_state, "time": time.strftime("%H:%M:%S")}

    def report(self):
        with self._lock:
            lat = sorted(self.lat)
            p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None
            per_class = {}
            drifting = []
            for cls, n in self.predicted.items():
                rate = self.corrected[cls] / n if n else 0.0
                per_class[cls] = {"predictions": n, "corrections": self.corrected[cls], "correction_rate": round(rate, 2)}
                if n >= self.min_n and rate > self.drift_rate:
                    drifting.append(cls)
            labels = ["<0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", ">=0.8"]
            return {
                "status": "ok" if self.model_loaded and not self.alerts else "degraded",
                "model_loaded": self.model_loaded, "model_error": self.model_error, "detector": self.detector,
                "camera": self.camera, "uptime_s": int(time.time() - self.started),
                "scans": self.scans, "no_face": self.no_face, "not_sure": self.not_sure,
                "failures": self.failures, "busy_replies": self.busy,
                "latency_ms_p95": p95, "confidence_distribution": dict(zip(labels, self.conf_hist)),
                "per_class": per_class,
                "drift": {"flag": bool(drifting), "classes": drifting,
                          "rule": "correction rate > %.0f%% with at least %d readings" % (100 * self.drift_rate, self.min_n)},
                "alerts": list(self.alerts),
            }
