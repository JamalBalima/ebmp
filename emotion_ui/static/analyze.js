/* Expression Analysis page: talks to the Flask JSON API (see emotion_ui/__init__.py). */
(function () {
  "use strict";
  var LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"];
  var CORE = { angry: "anger", disgust: "anger", fear: "fear", happy: "joy", neutral: "neutral", sad: "sadness", surprise: "surprise" };
  var SCAN_FRAMES = 10, SCAN_GAP_MS = 200, DYNAMIC_EVERY_MS = 30000; // 5 frames/s for 2 s

  var $ = function (id) { return document.getElementById(id); };
  var video = $("video"), photo = $("photo"), overlay = $("overlay"), audio = $("audio");
  var stream = null, uploaded = null, lastResult = null, current = null, played = [], playIdx = -1;
  var mode = "static", dynamicTimer = null, busy = false, emotionDisabled = false, session = null;

  // ---------- helpers ----------
  function toast(msg) { var t = $("toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(t._h); t._h = setTimeout(function () { t.classList.remove("show"); }, 3200); }
  function banner(msg) { var b = $("banner"); if (!msg) { b.hidden = true; return; } b.textContent = msg; b.hidden = false; }
  function cap(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : ""; }
  function api(path, body) {
    return fetch(path, { method: body === undefined ? "GET" : "POST", headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body), credentials: "same-origin" })
      .then(function (r) { return r.json().catch(function () { return { status: "error", message: "Server error " + r.status }; }); })
      .then(function (d) {
        if (d.session) { session = d.session; renderHistory(); }
        if (d.status === "busy") toast(d.message);
        if (d.status === "error") {
          if (d.emotion_mode_disabled) disableEmotion();
          toast(d.message + (d.request_id ? " (ref " + d.request_id + ")" : ""));
        }
        return d;
      })
      .catch(function () { toast("Cannot reach the server. Is the Flask application running?"); return { status: "error" }; });
  }
  function setAnalyzeEnabled() { $("btn-analyze").disabled = busy || emotionDisabled || !(stream || uploaded); }
  function disableEmotion() {
    emotionDisabled = true; setMode("static");
    banner("Emotion detection is paused after repeated errors. Pick a category with “Select Another Category”; the player still works.");
    setAnalyzeEnabled();
  }

  // ---------- image input ----------
  $("btn-upload").onclick = function () { $("file").click(); };
  $("btn-webcam").onclick = function () {
    if (stream) { stopWebcam(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { heartbeat("unavailable"); toast("This browser cannot use a webcam. Upload an image instead."); return; }
    navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } }).then(function (s) {
      stream = s; video.srcObject = s; video.hidden = false; photo.hidden = true; uploaded = null;
      $("placeholder").hidden = true; $("btn-webcam").textContent = "Stop Webcam"; $("btn-webcam").setAttribute("aria-pressed", "true"); $("input-status").textContent = "Camera active."; clearOverlay(); setAnalyzeEnabled(); heartbeat("on");
    }).catch(function () { heartbeat("denied"); toast("Camera permission was denied or no camera was found. You can upload an image instead."); });
  };
  function stopWebcam() {
    if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
    if (stream) heartbeat("off");
    stream = null; video.srcObject = null; video.hidden = true; $("btn-webcam").setAttribute("aria-pressed", "false"); $("input-status").textContent = uploaded ? "Image ready." : "No image or camera selected."; $("btn-webcam").textContent = "Use Webcam";
    if (!uploaded) $("placeholder").hidden = false;
    clearOverlay(); setAnalyzeEnabled();
  }
  $("file").onchange = function (e) {
    var f = e.target.files[0]; if (!f) return;
    var r = new FileReader();
    r.onload = function () { stopWebcam(); uploaded = r.result; photo.src = uploaded; $("input-status").textContent = "Image ready."; photo.hidden = false; $("placeholder").hidden = true; clearOverlay(); setAnalyzeEnabled(); };
    if (!f.type.startsWith("image/")) { toast("Choose an image file."); e.target.value = ""; return; }
    r.onerror = function () { toast("Unable to read the image."); };
    r.readAsDataURL(f); e.target.value = "";
  };
  function grabFrame() {
    var c = document.createElement("canvas"), s = Math.min(1, 640 / video.videoWidth);
    c.width = Math.round(video.videoWidth * s); c.height = Math.round(video.videoHeight * s);
    c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.85);
  }
  function collectFrames() {
    if (!stream) return Promise.resolve(uploaded ? [uploaded] : []);
    return new Promise(function (resolve) {
      var frames = [];
      (function next() { frames.push(grabFrame()); if (frames.length >= SCAN_FRAMES) resolve(frames); else setTimeout(next, SCAN_GAP_MS); })();
    });
  }

  // ---------- analysis ----------
  function analyze(silent) {
    if (busy || emotionDisabled || !(stream || uploaded)) return Promise.resolve(null);
    busy = true; setAnalyzeEnabled(); $("btn-analyze").textContent = stream ? "Scanning (2 s)…" : "Analyzing…";
    return collectFrames().then(function (frames) { return api("/api/detect", { frames: frames }); })
      .then(function (d) {
        busy = false; $("btn-analyze").textContent = "Analyze Expression"; setAnalyzeEnabled();
        if (d.status === "no_face") { if (!silent) toast(d.message); clearOverlay(); return d; }
        if (d.status !== "ok") return d;
        lastResult = d.result; renderResult(d.result);
        if (mode === "dynamic" && d.mood_changed) { toast("Mood changed to " + session.current + " after " + session.agree_needed + " agreeing scans"); recommend(); }
        return d;
      });
  }
  $("btn-analyze").onclick = function () { analyze(false); };

  function renderResult(r) {
    $("pred").textContent = cap(r.category); $("pred").style.color = "var(--" + r.category + ")";
    $("pred-raw").textContent = "model label: " + r.top;
    $("conf").textContent = Math.round(r.confidence * 100) + "%";
    $("conf-note").textContent = r.not_sure ? "below the 55% threshold" : "above the 55% threshold";
    $("conf").parentNode.classList.toggle("low", r.not_sure);
    renderBars(r.probabilities, r.top);
    $("meta").textContent = "Faces found in " + r.frames_used + " of " + r.frames_sent + " frame(s) · " + r.latency_ms + " ms · " + r.detector + " face detector";
    drawBox(r.face_box, r.image_size, r.category);
    var ns = $("notsure");
    if (r.not_sure) {
      var a = CORE[r.top], b = CORE[r.runner_up];
      $("notsure-text").textContent = "The best guess is " + r.top + " (" + Math.round(r.confidence * 100) + "%), close to " + r.runner_up + ". Which is closer to how you feel?";
      var box = $("notsure-choices"); box.innerHTML = "";
      [a, b].filter(function (v, i, arr) { return arr.indexOf(v) === i; }).forEach(function (c) { box.appendChild(chip(c, function () { correct(c, null); })); });
      box.appendChild(chip("Something else…", function () { openPicker(); }));
      ns.hidden = false;
    } else ns.hidden = true;
  }
  function renderBars(p, top) {
    var el = $("bars"); el.innerHTML = "";
    LABELS.forEach(function (l) {
      var v = p ? p[l] : 0, row = document.createElement("div");
      row.className = "bar" + (l === top ? " top" : "");
      row.innerHTML = '<span class="name">' + cap(l) + '</span><div class="track"><div class="fill" style="background:var(--' + l + ')"></div></div><span class="pct">' + (p ? Math.round(v * 100) + "%" : "—") + "</span>";
      el.appendChild(row);
      requestAnimationFrame(function () { row.querySelector(".fill").style.width = (v * 100) + "%"; });
    });
  }
  function mediaRect() {
    var m = stream ? video : photo, box = $("preview").getBoundingClientRect(), r = m.getBoundingClientRect();
    return { x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height, W: box.width, H: box.height };
  }
  function drawBox(b, size, cat) {
    var m = mediaRect(), ctx = overlay.getContext("2d");
    overlay.width = m.W; overlay.height = m.H; ctx.clearRect(0, 0, m.W, m.H);
    if (!b || !size) return;
    var sx = m.w / size[0], sy = m.h / size[1];
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--" + cat) || "#22c55e";
    ctx.lineWidth = 3; ctx.strokeRect(m.x + b[0] * sx, m.y + b[1] * sy, b[2] * sx, b[3] * sy);
  }
  function clearOverlay() { overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height); }

  // ---------- categories, correction, refinement ----------
  function chip(label, fn) { var c = document.createElement("button"); c.className = "chip"; c.textContent = cap(label); c.onclick = fn; return c; }
  function openPicker() { $("picker").hidden = false; $("btn-other").setAttribute("aria-expanded", "true"); $("picker").scrollIntoView({ behavior: "smooth", block: "nearest" }); }
  $("btn-other").onclick = function () { var p = $("picker"); p.hidden = !p.hidden; $("btn-other").setAttribute("aria-expanded", String(!p.hidden)); };
  Array.prototype.forEach.call(document.querySelectorAll("#core-choices .chip"), function (b) {
    b.onclick = function () {
      var cat = b.getAttribute("data-cat");
      Array.prototype.forEach.call(document.querySelectorAll("#core-choices .chip"), function (x) { x.classList.toggle("on", x === b); });
      var refs = $("ref-choices"); refs.innerHTML = "";
      (window.EBMP.refinements[cat] || []).forEach(function (r) { refs.appendChild(chip(r, function () { correct(cat, r); })); });
      refs.appendChild(chip("Just " + cat, function () { correct(cat, null); }));
    };
  });
  function correct(cat, ref) {
    api("/api/correct", { category: cat, refinement: ref }).then(function (d) {
      if (d.status !== "ok") return;
      $("notsure").hidden = true; $("picker").hidden = true; $("btn-other").setAttribute("aria-expanded", "false");
      $("pred").textContent = cap(ref || cat); $("pred").style.color = "var(--" + cat + ")";
      $("pred-raw").textContent = "set by you" + (ref ? " (" + cat + ")" : "");
      $("conf").textContent = "—"; $("conf-note").textContent = d.stored_label ? "saved as a label" : "not stored";
      $("conf").parentNode.classList.remove("low");
      loadSong(d.song, true);
    });
  }

  // ---------- recommendation and playback ----------
  function recommend() {
    var cat = session && session.current;
    if (!cat && lastResult && lastResult.not_sure) { toast("Confirm a category first — the model is not sure."); return; }
    api("/api/recommend", cat ? { category: cat } : {}).then(function (d) { if (d.status === "ok") loadSong(d.song, true); });
  }
  $("btn-recommend").onclick = recommend;
  function loadSong(s, push) {
    current = s;
    if (push) { played = played.slice(0, playIdx + 1); played.push(s); playIdx = played.length - 1; }
    $("song-title").textContent = s.title;
    $("song-artist").textContent = [s.artist, s.album].filter(Boolean).join(" · ") || "Local library";
    var cat = (session && session.current) || "neutral", ref = session && session.refinement;
    $("song-cat").textContent = "Category: " + cap(ref || cat);
    $("song-why").textContent = "Why: " + s.reason;
    var art = $("art"); if (s.art_url) { art.style.backgroundImage = "url('" + s.art_url + "')"; art.firstElementChild.hidden = true; }
    else { art.style.backgroundImage = ""; art.firstElementChild.hidden = false; }
    audio.src = s.url; audio.play().catch(function () { toast("Press Play / Pause to start the song."); });
  }
  $("btn-play").onclick = function () { if (!current) { recommend(); return; } if (audio.paused) audio.play(); else audio.pause(); };
  $("btn-next").onclick = function () { if (playIdx < played.length - 1) { playIdx++; loadSong(played[playIdx], false); } else recommend(); };
  $("btn-prev").onclick = function () { if (playIdx > 0) { playIdx--; loadSong(played[playIdx], false); } else toast("No previous song."); };
  audio.ontimeupdate = function () { $("progress-bar").style.width = (audio.duration ? 100 * audio.currentTime / audio.duration : 0) + "%"; };
  audio.onended = function () {
    if (mode === "dynamic" && stream) analyze(true).then(function () { recommend(); });  // rescan at song end
    else recommend();
  };
  function rate(useful) {
    if (!current) { toast("Play a recommendation first."); return; }
    api("/api/feedback", { song_id: current.id, useful: useful }).then(function (d) {
      if (d.status === "ok") toast(useful ? "Thanks — this song will rank higher for this mood." : "Thanks — this song will rank lower for this mood.");
    });
  }
  $("btn-yes").onclick = function () { rate(true); };
  $("btn-no").onclick = function () { rate(false); };

  // ---------- privacy ----------
  $("consent").onchange = function () { api("/api/consent", { consent_labels: this.checked }); };
  $("btn-clear").onclick = function () {
    api("/api/clear", {}).then(function (d) {
      if (d.status !== "ok") return;
      uploaded = null; $("input-status").textContent = stream ? "Camera active." : "No image or camera selected."; $("conf").parentNode.classList.remove("low"); photo.hidden = true; photo.removeAttribute("src"); if (!stream) $("placeholder").hidden = false;
      lastResult = null; clearOverlay(); renderBars(null); $("pred").textContent = "—"; $("pred-raw").textContent = "";
      $("conf").textContent = "—"; $("conf-note").textContent = ""; $("notsure").hidden = true; $("meta").textContent = "";
      setAnalyzeEnabled();
      toast("Image data cleared" + (d.removed_labels ? "; " + d.removed_labels + " stored label(s) deleted." : "."));
    });
  };

  // ---------- mood mode and history ----------
  function setMode(m) {
    mode = m; $("mode-static").setAttribute("aria-pressed", String(m === "static")); $("mode-dynamic").setAttribute("aria-pressed", String(m === "dynamic")); $("mode-static").classList.toggle("on", m === "static"); $("mode-dynamic").classList.toggle("on", m === "dynamic");
    $("mode-text").textContent = m === "static" ? "Static: music stays matched to the confirmed mood."
      : "Dynamic: rescans every 30 s and at the end of each song while the webcam is on; the music changes only after 3 agreeing scans.";
    clearInterval(dynamicTimer);
    if (m === "dynamic") dynamicTimer = setInterval(function () { if (stream) analyze(true); }, DYNAMIC_EVERY_MS);
    api("/api/settings", { mode: m });
  }
  $("mode-static").onclick = function () { setMode("static"); };
  $("mode-dynamic").onclick = function () { if (emotionDisabled) { toast("Emotion detection is paused."); return; } setMode("dynamic"); };
  function renderHistory() {
    var h = $("history"), items = (session && session.history) || [];
    h.innerHTML = items.length ? "" : '<span class="empty">No readings yet.</span>';
    items.slice().reverse().forEach(function (r) {
      var d = document.createElement("div"); d.className = "reading" + (r.not_sure ? " unsure" : "") + (r.source === "you" ? " you" : "");
      d.style.background = "var(--" + r.category + ")";
      d.innerHTML = "<b>" + cap(r.refinement || r.category) + "</b>" + r.t + "<br>" +
        (r.source === "you" ? "set by you" : Math.round(r.confidence * 100) + "%" + (r.not_sure ? " · not sure" : ""));
      h.appendChild(d);
    });
  }

  // ---------- health heartbeat (camera state for the Health Monitor) ----------
  function heartbeat(state) {
    fetch("/api/heartbeat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ camera: state }) }).catch(function () {});
  }
  setInterval(function () { if (stream) heartbeat(stream.active ? "on" : "off"); }, 30000);

  // ---------- start ----------
  renderBars(null);
  api("/api/health").then(function (h) {
    if (!h.model_loaded) disableEmotion();
  });
  setAnalyzeEnabled();
})();
