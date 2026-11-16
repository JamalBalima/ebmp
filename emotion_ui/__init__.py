"""Expression Analysis page (CSCE 5214 Phase 4, Group 3).

Register on the existing Flask app:
    from emotion_ui import create_blueprint
    app.register_blueprint(create_blueprint())
"""
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from flask import Blueprint, jsonify, make_response, render_template, request, send_from_directory

from .emotion_service import EmotionService, NoFaceError, CORE_OF
from .health import HealthMonitor
from .recommender import Recommender, REFINEMENTS, TARGETS
from .session_store import FeedbackService, FeedbackStore, PrivacyManager, SessionStore

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
log = logging.getLogger("emotion_ui")
COOKIE = "ebmp_sid"
ESCALATE_AFTER = 3


def create_blueprint():
    bp = Blueprint("emotion_ui", __name__, template_folder="templates", static_folder="static",
                   static_url_path="/emotion_ui/static")
    store = SessionStore()
    labels = FeedbackStore()
    feedback, privacy = FeedbackService(labels), PrivacyManager(labels)
    rec = Recommender()
    service, card = None, {}
    try:
        service = EmotionService()  # loaded once at start-up (QA1); refuses a model without a matching label map (AC2)
        card = service.card
    except Exception as e:  # QA2: app still works as a normal player without the model
        log.exception("Emotion model failed to load")
        health_error = str(e)
    else:
        health_error = None
    health = HealthMonitor(card.get("monitoring"))
    health.model_loaded, health.model_error = service is not None, health_error
    health.detector = service.detector.name if service else None
    scan_cfg = card.get("scan", {})
    max_frames = int(scan_cfg.get("max_frames", 10))
    timeout_s = float(scan_cfg.get("timeout_s", 2.0))
    worker = ThreadPoolExecutor(max_workers=1)  # one scan at a time (QA7)
    scan_lock = threading.Lock()

    def session():
        return store.get(request.cookies.get(COOKIE))

    def reply(sess, payload, status=200):
        payload.setdefault("session", sess.state())
        resp = make_response(jsonify(payload), status)
        resp.set_cookie(COOKIE, sess.id, httponly=True, samesite="Lax")
        return resp

    def fail(sess, code, message, status):
        """Single error boundary (QA3): structured error, request id, escalation after repeated failures."""
        rid = uuid.uuid4().hex[:8]
        sess.failures += 1
        escalated = sess.failures >= ESCALATE_AFTER
        health.log("error", request_id=rid, code=code, session=sess.id[:8])  # no image data is logged
        if escalated:
            health.alert(code, rid)
        return reply(sess, {"status": "error", "code": code, "message": message, "request_id": rid,
                            "emotion_mode_disabled": escalated}, status)

    # ---- pages and media --------------------------------------------------
    @bp.route("/analyze")
    def analyze_page():
        sess = session()
        resp = make_response(render_template("analyze.html", refinements=REFINEMENTS,
                                             categories=list(TARGETS.keys()),
                                             model_loaded=service is not None))
        resp.set_cookie(COOKIE, sess.id, httponly=True, samesite="Lax")
        return resp

    @bp.route("/media/songs/<path:name>")
    def song_file(name):
        return send_from_directory(os.path.join(ROOT, "WD_INNOVATIVE", "songs"), name)

    @bp.route("/media/art/<path:name>")
    def art_file(name):
        return send_from_directory(os.path.join(ROOT, "WD_INNOVATIVE", "images"), name)

    # ---- API ----------------------------------------------------------------
    @bp.route("/api/detect", methods=["POST"])
    @bp.route("/api/detect_emotion", methods=["POST"])  # Phase 2 name, kept as an alias
    def detect_emotion():
        sess = session()
        if service is None:
            return fail(sess, "model_unavailable", "The emotion model is not available. "
                        "You can still pick a category and play music.", 503)
        frames = (request.get_json(silent=True) or {}).get("frames") or []
        if not frames:
            return fail(sess, "no_image", "No image was sent.", 400)
        if not scan_lock.acquire(blocking=False):  # QA7: reply "busy" at once instead of queueing
            health.log("busy", session=sess.id[:8])
            return reply(sess, {"status": "busy", "message": "A scan is already running. Try again in a moment."}, 429)
        rid, t0 = uuid.uuid4().hex[:8], time.time()
        future = worker.submit(service.analyse, frames[:max_frames])
        future.add_done_callback(lambda _f: scan_lock.release())  # held until the scan really ends
        try:
            result = future.result(timeout=timeout_s)  # QA2: scans time out after 2 s
        except FutureTimeout:
            return fail(sess, "timeout", "The scan took longer than %.0f s. Music keeps playing; try again." % timeout_s, 504)
        except NoFaceError:
            sess.failures = 0  # not a system fault
            health.log("no_face", request_id=rid, frames=len(frames))
            return reply(sess, {"status": "no_face",
                                "message": "No face found. Face the camera in good light and try again."})
        except ValueError as e:
            return fail(sess, "bad_image", str(e), 400)
        except Exception as e:
            log.exception("inference error")
            return fail(sess, "inference_error", "Analysis failed (%s)." % type(e).__name__, 500)
        result["latency_ms"] = int((time.time() - t0) * 1000)
        sess.failures = 0
        changed = sess.record_reading(result)
        health.log("scan", request_id=rid, session=sess.id[:8], latency_ms=result["latency_ms"],
                   frames=result["frames_used"], top=result["top"], confidence=result["confidence"],
                   not_sure=result["not_sure"], detector=result["detector"])
        return reply(sess, {"status": "ok", "result": result, "mood_changed": changed, "request_id": rid})

    @bp.route("/api/recommend", methods=["POST"])
    def recommend():
        sess = session()
        body = request.get_json(silent=True) or {}
        cat = body.get("category") or sess.current or "neutral"
        if cat not in TARGETS:
            return fail(sess, "bad_category", "Unknown category %r." % cat, 400)
        ref = body.get("refinement") or sess.refinement
        song = rec.recommend(cat, ref, sess.ratings, exclude=list(sess.played)[-3:])
        sess.played.append(song["id"])
        return reply(sess, {"status": "ok", "song": song, "category": cat, "refinement": ref})

    @bp.route("/api/correct", methods=["POST"])
    def correct():
        sess = session()
        body = request.get_json(silent=True) or {}
        cat, ref = body.get("category"), body.get("refinement")
        if cat not in TARGETS or (ref and ref not in REFINEMENTS.get(cat, [])):
            return fail(sess, "bad_category", "Unknown category.", 400)
        model_top = sess.last_result["top"] if sess.last_result else None
        stored = feedback.correct(sess, cat, ref)
        health.log("correction", session=sess.id[:8], model_top=model_top, label=cat, refinement=ref,
                   changed=bool(model_top) and CORE_OF.get(model_top) != cat, stored=stored)
        song = rec.recommend(cat, ref, sess.ratings, exclude=list(sess.played)[-3:])
        sess.played.append(song["id"])
        return reply(sess, {"status": "ok", "song": song, "stored_label": stored})

    @bp.route("/api/feedback", methods=["POST"])
    def api_feedback():
        sess = session()
        body = request.get_json(silent=True) or {}
        if "song_id" not in body or "useful" not in body:
            return fail(sess, "bad_feedback", "song_id and useful are required.", 400)
        feedback.rate(sess, body["song_id"], bool(body["useful"]))
        health.log("rating", session=sess.id[:8], song_id=body["song_id"], useful=bool(body["useful"]))
        return reply(sess, {"status": "ok"})

    @bp.route("/api/settings", methods=["POST"])
    def settings():
        sess = session()
        body = request.get_json(silent=True) or {}
        if body.get("mode") in ("static", "dynamic"):
            sess.mode = body["mode"]
            sess.pending.clear()
        if "consent_labels" in body:
            privacy.set_consent(sess, body["consent_labels"])
        return reply(sess, {"status": "ok"})

    @bp.route("/api/consent", methods=["POST"])  # name used in the Phase 3 component diagram
    def consent():
        sess = session()
        privacy.set_consent(sess, (request.get_json(silent=True) or {}).get("consent_labels"))
        return reply(sess, {"status": "ok"})

    @bp.route("/api/clear", methods=["POST"])
    def clear():
        sess = session()
        removed = privacy.clear(sess)
        health.log("clear", session=sess.id[:8], removed_labels=removed)
        return reply(sess, {"status": "ok", "removed_labels": removed})

    @bp.route("/api/heartbeat", methods=["POST"])
    def heartbeat():
        state = (request.get_json(silent=True) or {}).get("camera", "unknown")
        if state in ("on", "off", "denied", "unavailable"):
            health.heartbeat(state)
        return jsonify({"status": "ok"})

    @bp.route("/api/health")
    def api_health():
        r = health.report()
        r["songs"] = len(rec.songs)
        return jsonify(r)

    return bp
