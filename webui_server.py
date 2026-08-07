#!/usr/bin/env python3
"""
webui_server.py
Malutki lokalny serwer webowy (Flask) do make_lyrics_fixed.py.

Otwiera w przegladarce prosty formularz: wrzucasz plik audio, ustawiasz
parametry i klikasz "Generuj test". Serwer w tle odpala
make_lyrics_fixed.py, a w przegladarce widzisz logi na zywo, podglad
wideo (napisy nalozone na szachownice, zeby widziec przezroczystosc bez
potrzeby DaVinci) oraz linki do pobrania gotowego .mov (i .ass, jesli
zaznaczysz "zachowaj .ass").

WYMAGANIA:
    pip install flask
    (ffmpeg w PATH + faster-whisper - tak jak dla samego make_lyrics.py)

URUCHOMIENIE:
    python webui_server.py
    -> otworzy sie automatycznie w przegladarce pod http://127.0.0.1:5050
"""

import io
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path

try:
    from flask import Flask, request, jsonify, send_from_directory, Response
except ImportError:
    sys.exit(
        "Brak biblioteki Flask.\n"
        "Zainstaluj: pip install flask\n"
        "(sam make_lyrics.py jej nie potrzebuje - to jest wymagane tylko dla tego interfejsu WWW)"
    )

HERE = Path(__file__).resolve().parent
SCRIPT_PATH = HERE / "make_lyrics_fixed.py"
if not SCRIPT_PATH.exists():
    # fallback na oryginalny skrypt, gdyby ktos usunal wersje naprawiona
    SCRIPT_PATH = HERE / "make_lyrics.py"

UPLOAD_DIR = HERE / "webui_uploads"
OUTPUT_DIR = HERE / "webui_output"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB, na wszelki wypadek

JOBS = {}  # job_id -> dict(status, log:list[str], mov, ass, preview, error)
JOBS_LOCK = threading.Lock()


def _append_log(job_id: str, line: str):
    with JOBS_LOCK:
        JOBS[job_id]["log"].append(line)


def make_checkerboard_png(path: Path, width: int, height: int, tile: int = 32):
    """Generuje szachownice (do wizualizacji kanalu alfa w przegladarce,
    bo zwykly <video> nie potrafi odtworzyc ProRes 4444 z alpha)."""
    from PIL import Image
    c1 = (60, 60, 60)
    c2 = (110, 110, 110)
    im = Image.new("RGB", (width, height))
    px = im.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = c1 if ((x // tile) + (y // tile)) % 2 == 0 else c2
    im.save(path)


def run_job(job_id: str, audio_path: Path, output_path: Path, args: list):
    try:
        JOBS[job_id]["status"] = "running"
        cmd = [sys.executable, str(SCRIPT_PATH), "--audio", str(audio_path),
               "--output", str(output_path)] + args
        _append_log(job_id, "$ " + " ".join(cmd))

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=str(HERE),
        )
        for line in proc.stdout:
            _append_log(job_id, line.rstrip("\n"))
        proc.wait()

        if proc.returncode != 0:
            JOBS[job_id]["status"] = "error"
            _append_log(job_id, f"[BLAD] proces zakonczyl sie kodem {proc.returncode}")
            return

        if not output_path.exists() or output_path.stat().st_size == 0:
            JOBS[job_id]["status"] = "error"
            _append_log(job_id, "[BLAD] proces zakonczyl sie OK, ale plik wyjsciowy nie powstal.")
            return

        # --- podglad: napisy na szachownicy, h264, zeby dalo sie odtworzyc w <video> ---
        _append_log(job_id, "[podglad] renderowanie podgladu na szachownicy...")
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(output_path)],
            capture_output=True, text=True,
        )
        try:
            w_str, h_str = probe.stdout.strip().split(",")
            width, height = int(w_str), int(h_str)
        except Exception:
            width, height = 1920, 1080

        checker_png = output_path.with_name(output_path.stem + "_checker.png")
        make_checkerboard_png(checker_png, width, height)

        preview_path = output_path.with_name(output_path.stem + "_preview.mp4")
        has_audio = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(output_path)],
            capture_output=True, text=True,
        ).stdout.strip() != ""

        preview_cmd = [
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(checker_png),
            "-i", str(output_path),
            "-filter_complex", "[0:v][1:v]overlay=shortest=1,format=yuv420p[v]",
            "-map", "[v]",
        ]
        if has_audio:
            preview_cmd += ["-map", "1:a", "-c:a", "aac"]
        preview_cmd += ["-c:v", "libx264", "-crf", "20", "-shortest", str(preview_path)]

        pv = subprocess.run(preview_cmd, capture_output=True, text=True)
        if pv.returncode != 0:
            _append_log(job_id, "[podglad] nie udalo sie wygenerowac podgladu (nie krytyczne):")
            _append_log(job_id, pv.stderr[-1500:])
            preview_path = None

        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["mov"] = output_path.name
            ass_candidate = output_path.with_suffix(".ass")
            JOBS[job_id]["ass"] = ass_candidate.name if ass_candidate.exists() else None
            JOBS[job_id]["preview"] = preview_path.name if preview_path else None
        _append_log(job_id, "[gotowe] Generacja zakonczona.")

    except Exception as e:
        JOBS[job_id]["status"] = "error"
        _append_log(job_id, f"[WYJATEK] {e!r}")


@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/generate", methods=["POST"])
def generate():
    f = request.files.get("audio")
    if not f or f.filename == "":
        return jsonify({"error": "Nie wybrano pliku audio."}), 400

    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    safe_name = "".join(c for c in f.filename if c.isalnum() or c in "._- ") or "audio"
    audio_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
    f.save(str(audio_path))

    output_path = job_dir / "output.mov"

    def flag(name):
        return request.form.get(name) in ("1", "true", "on", "yes")

    args = [
        "--device", request.form.get("device", "cpu"),
        "--model", request.form.get("model", "small"),
        "--language", request.form.get("language", "pl") or "pl",
        "--max-words", str(request.form.get("max_words", "2")),
        "--pause-gap", str(request.form.get("pause_gap", "0.7")),
        "--hold-tail", str(request.form.get("hold_tail", "0.25")),
        "--pop-ms", str(request.form.get("pop_ms", "150")),
        "--fontsize", str(request.form.get("fontsize", "100")),
        "--anim", request.form.get("anim", "mixed"),
    ]
    if flag("no_audio"):
        args.append("--no-audio")
    if flag("keep_ass"):
        args.append("--keep-ass")
    if not flag("uppercase"):
        args.append("--no-uppercase")

    JOBS[job_id] = {"status": "queued", "log": [], "mov": None, "ass": None, "preview": None}
    t = threading.Thread(target=run_job, args=(job_id, audio_path, output_path, args), daemon=True)
    t.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "nieznane zadanie"}), 404
    with JOBS_LOCK:
        return jsonify({
            "status": job["status"],
            "log": job["log"],
            "mov": job["mov"],
            "ass": job["ass"],
            "preview": job["preview"],
        })


@app.route("/files/<job_id>/<path:filename>")
def files(job_id, filename):
    job_dir = OUTPUT_DIR / job_id
    return send_from_directory(str(job_dir), filename, as_attachment=filename.endswith((".mov", ".ass")))


INDEX_HTML = """<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>make_lyrics - test generacji</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; background:#111417; color:#e8e8e8; margin:0; padding:24px; }
  .wrap { max-width: 880px; margin: 0 auto; }
  h1 { font-size: 20px; font-weight: 600; margin-bottom: 4px; }
  p.sub { color:#9aa0a6; margin-top:0; margin-bottom: 24px; font-size: 14px; }
  .card { background:#1b1f24; border:1px solid #2a2f36; border-radius:10px; padding:20px; margin-bottom:18px; }
  label { display:block; font-size:13px; color:#c7ccd1; margin-bottom:4px; margin-top:12px; }
  input[type=text], input[type=number], select {
    width:100%; box-sizing:border-box; background:#0f1215; color:#e8e8e8;
    border:1px solid #333a42; border-radius:6px; padding:8px 10px; font-size:14px;
  }
  .row { display:grid; grid-template-columns: 1fr 1fr; gap:16px; }
  .row3 { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:16px; }
  .checks { display:flex; gap:24px; margin-top:16px; }
  .checks label { display:flex; align-items:center; gap:8px; margin:0; font-size:14px; color:#e8e8e8; }
  input[type=file] { width:100%; padding:10px; background:#0f1215; border:1px dashed #3a4149; border-radius:8px; color:#c7ccd1; }
  button { margin-top:20px; background:#5b8cff; color:white; border:none; padding:11px 18px; border-radius:8px; font-size:15px; font-weight:600; cursor:pointer; }
  button:disabled { background:#3a4149; cursor:not-allowed; }
  #log { background:#0a0c0e; border:1px solid #2a2f36; border-radius:8px; padding:12px; height:220px; overflow-y:auto; font-family: ui-monospace, Menlo, monospace; font-size:12.5px; white-space:pre-wrap; color:#9ddc8a; }
  .status { font-size:13px; margin-bottom:8px; color:#9aa0a6; }
  video { width:100%; border-radius:8px; margin-top:10px; background:#000; }
  .links { display:flex; gap:12px; margin-top:12px; }
  .links a { background:#2a2f36; color:#e8e8e8; text-decoration:none; padding:8px 14px; border-radius:6px; font-size:13px; }
  .links a:hover { background:#343b44; }
  .hint { font-size:12px; color:#787f87; margin-top:6px; }
  .badge-err { color:#ff8a8a; }
  .badge-ok { color:#8affa0; }
</style>
</head>
<body>
<div class="wrap">
  <h1>make_lyrics - test generacji</h1>
  <p class="sub">Wrzuc plik audio, ustaw parametry i uruchom testowa generacje lyric-video z przezroczystym tlem.</p>

  <div class="card">
    <label>Plik audio / wideo z wokalem</label>
    <input type="file" id="audio" accept="audio/*,video/*">

    <div class="row" style="margin-top:16px;">
      <div>
        <label>Urzadzenie (device)</label>
        <select id="device">
          <option value="cpu" selected>cpu (bezpieczne, wolniejsze)</option>
          <option value="cuda">cuda (GPU, jesli dostepne)</option>
        </select>
      </div>
      <div>
        <label>Model Whisper</label>
        <select id="model">
          <option value="tiny">tiny (najszybszy, do testu)</option>
          <option value="base">base</option>
          <option value="small" selected>small (domyslny)</option>
          <option value="medium">medium</option>
          <option value="large-v3">large-v3 (najwolniejszy, najdokladniejszy)</option>
        </select>
      </div>
    </div>

    <div class="row3">
      <div>
        <label>Jezyk (pl / en / auto)</label>
        <input type="text" id="language" value="pl">
      </div>
      <div>
        <label>Max slow w linijce</label>
        <input type="number" id="max_words" value="2" min="1" max="12">
      </div>
      <div>
        <label>Rozmiar fontu</label>
        <input type="number" id="fontsize" value="100" min="20" max="300">
      </div>
    </div>

    <div class="row3">
      <div>
        <label>Pauza wymuszajaca nowa linijke (s)</label>
        <input type="number" id="pause_gap" value="0.7" step="0.1" min="0.1">
      </div>
      <div>
        <label>Ile linijka zostaje po ostatnim slowie (s)</label>
        <input type="number" id="hold_tail" value="0.25" step="0.05" min="0">
      </div>
      <div>
        <label>Czas animacji pop-in (ms)</label>
        <input type="number" id="pop_ms" value="150" step="10" min="20">
      </div>
    </div>

    <div class="row">
      <div>
        <label>Styl animacji</label>
        <select id="anim">
          <option value="mixed" selected>mixed (losowe warianty: pop-in / z lewej / z gory / z dolu + dynamiczny fontsize)</option>
          <option value="pop">pop (stary, pojedynczy styl pop-in)</option>
        </select>
      </div>
      <div>
        <label>&nbsp;</label>
        <div class="checks" style="margin-top:8px;">
          <label><input type="checkbox" id="uppercase" checked> WIELKIE LITERY</label>
        </div>
      </div>
    </div>

    <div class="checks">
      <label><input type="checkbox" id="no_audio"> bez sciezki audio w wyniku</label>
      <label><input type="checkbox" id="keep_ass" checked> zachowaj plik .ass</label>
    </div>

    <button id="go">Generuj test</button>
    <div class="hint">Pierwsze uruchomienie moze chwile potrwac (pobieranie modelu Whisper).</div>
  </div>

  <div class="card" id="progressCard" style="display:none;">
    <div class="status" id="statusLine">Status: w kolejce...</div>
    <div id="log"></div>
  </div>

  <div class="card" id="resultCard" style="display:none;">
    <div class="status" id="resultStatus"></div>
    <video id="preview" controls></video>
    <div class="hint">Podglad: napisy nalozone na szachownice (tak wizualizujemy przezroczyste tlo w przegladarce). Prawdziwy plik .mov ma pelny kanal alfa i nadaje sie do DaVinci Resolve.</div>
    <div class="links" id="downloadLinks"></div>
  </div>
</div>

<script>
const goBtn = document.getElementById('go');
const progressCard = document.getElementById('progressCard');
const resultCard = document.getElementById('resultCard');
const logEl = document.getElementById('log');
const statusLine = document.getElementById('statusLine');

function val(id) { return document.getElementById(id).value; }
function checked(id) { return document.getElementById(id).checked; }

goBtn.addEventListener('click', async () => {
  const fileInput = document.getElementById('audio');
  if (!fileInput.files.length) { alert('Wybierz plik audio.'); return; }

  goBtn.disabled = true;
  goBtn.textContent = 'Generowanie...';
  progressCard.style.display = 'block';
  resultCard.style.display = 'none';
  logEl.textContent = '';
  statusLine.textContent = 'Status: wysylanie pliku...';

  const fd = new FormData();
  fd.append('audio', fileInput.files[0]);
  fd.append('device', val('device'));
  fd.append('model', val('model'));
  fd.append('language', val('language'));
  fd.append('max_words', val('max_words'));
  fd.append('pause_gap', val('pause_gap'));
  fd.append('hold_tail', val('hold_tail'));
  fd.append('pop_ms', val('pop_ms'));
  fd.append('fontsize', val('fontsize'));
  fd.append('anim', val('anim'));
  fd.append('uppercase', checked('uppercase') ? '1' : '0');
  fd.append('no_audio', checked('no_audio') ? '1' : '0');
  fd.append('keep_ass', checked('keep_ass') ? '1' : '0');

  let jobId;
  try {
    const res = await fetch('/generate', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.error) { statusLine.innerHTML = '<span class="badge-err">Blad: ' + data.error + '</span>'; goBtn.disabled = false; goBtn.textContent = 'Generuj test'; return; }
    jobId = data.job_id;
  } catch (e) {
    statusLine.innerHTML = '<span class="badge-err">Blad wysylki: ' + e + '</span>';
    goBtn.disabled = false; goBtn.textContent = 'Generuj test';
    return;
  }

  const poll = setInterval(async () => {
    const res = await fetch('/status/' + jobId);
    const data = await res.json();
    logEl.textContent = data.log.join('\\n');
    logEl.scrollTop = logEl.scrollHeight;
    statusLine.textContent = 'Status: ' + data.status;

    if (data.status === 'done' || data.status === 'error') {
      clearInterval(poll);
      goBtn.disabled = false;
      goBtn.textContent = 'Generuj test';

      if (data.status === 'done') {
        resultCard.style.display = 'block';
        document.getElementById('resultStatus').innerHTML = '<span class="badge-ok">Gotowe.</span>';
        const video = document.getElementById('preview');
        const links = document.getElementById('downloadLinks');
        links.innerHTML = '';
        if (data.preview) {
          video.src = '/files/' + jobId + '/' + data.preview;
          video.style.display = 'block';
        } else {
          video.style.display = 'none';
        }
        if (data.mov) {
          const a = document.createElement('a');
          a.href = '/files/' + jobId + '/' + data.mov;
          a.textContent = 'Pobierz .mov (ProRes 4444, alpha)';
          links.appendChild(a);
        }
        if (data.ass) {
          const a2 = document.createElement('a');
          a2.href = '/files/' + jobId + '/' + data.ass;
          a2.textContent = 'Pobierz .ass';
          links.appendChild(a2);
        }
      } else {
        resultCard.style.display = 'block';
        document.getElementById('resultStatus').innerHTML = '<span class="badge-err">Blad generacji - sprawdz log powyzej.</span>';
        document.getElementById('preview').style.display = 'none';
        document.getElementById('downloadLinks').innerHTML = '';
      }
    }
  }, 1000);
});
</script>
</body>
</html>
"""


def _open_browser_later(url, delay=1.2):
    def _run():
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()


if __name__ == "__main__":
    if shutil.which("ffmpeg") is None:
        print("UWAGA: nie znaleziono ffmpeg w PATH - generacja i tak sie nie uda.")
    port = 5050
    url = f"http://127.0.0.1:{port}"
    print(f"Uruchamiam serwer: {url}  (Ctrl+C aby zatrzymac)")
    _open_browser_later(url)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
