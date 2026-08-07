#!/usr/bin/env python3
"""
gui.py - lokalny interfejs graficzny (przegladarkowy) do make_lyrics.py
(wersja poprawiona po testach QA - patrz RAPORT_TESTOW_V2.md)

URUCHOMIENIE (Windows / PowerShell):
    pip install flask faster-whisper
    python gui.py
    -> otworzy sie okno przegladarki pod http://127.0.0.1:5000

Wszystko dziala lokalnie na Twoim komputerze - zaden plik nie jest
nigdzie wysylany. Flask jest tylko "silnikiem" do wyswietlenia formularza
i odpalenia make_lyrics.py w tle, z podgladem logu na zywo.

ZMIANY WZGLEDEM WERSJI TESTOWANEJ:
    - /download/<job_id> sprawdza teraz, czy zadanie faktycznie sie
      zakonczylo (job["done"]) i bez bledu (not job["error"]), zanim
      wysle plik. Poprzednio sprawdzal tylko czy plik istnieje na dysku -
      ffmpeg tworzy plik wyjsciowy na samym poczatku render_video() i
      dopisuje do niego w trakcie, wiec zbyt wczesne (albo powtorzone,
      albo z przerwanym zadaniem) wywolanie /download potrafilo zwrocic
      niedokonczony/uszkodzony plik .mov bez zadnego ostrzezenia.
    - dodano pole na tekst piosenki (lyrics_text) - przekazywane do
      make_lyrics.py jako --lyrics-text, pomaga Whisperowi w transkrypcji.
"""

import json
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file

BASE_DIR = Path(__file__).parent.resolve()
WORK_DIR = BASE_DIR / "work"
WORK_DIR.mkdir(exist_ok=True)
WORK_RETENTION_HOURS = 24
PRESETS_DIR = BASE_DIR / "presets"
PRESETS_DIR.mkdir(exist_ok=True)
SCRIPT_PATH = BASE_DIR / "make_lyrics.py"

app = Flask(__name__)
jobs = {}  # job_id -> dict(queue, output, done, error)


def _to_bool(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "on", "yes"}


def _probe_audio_duration(audio_path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", str(audio_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        return float(proc.stdout.strip())
    except Exception:
        return 0.0


def _build_preview_audio_clip(src_audio: Path, dst_audio: Path, start_sec: float, duration_sec: float):
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(src_audio),
        "-t", f"{duration_sec:.3f}",
        "-vn", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2",
        str(dst_audio),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"Nie udalo sie przygotowac klipu podgladowego: {result.stderr[-400:]}")


def _make_browser_preview(input_mov: Path, output_mp4: Path):
    cmd = [
        "ffmpeg", "-y", "-i", str(input_mov),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        str(output_mp4),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"Nie udalo sie wygenerowac podgladu MP4: {result.stderr[-400:]}")


def cleanup_old_work_dirs(max_age_hours: int = WORK_RETENTION_HOURS):
    """Usuwa stare katalogi zadan z WORK_DIR (np. 8-znakowe job_id)."""
    now = time.time()
    ttl_seconds = max(1, int(max_age_hours)) * 3600
    removed = 0
    reclaimed_bytes = 0

    for d in WORK_DIR.iterdir():
        if not d.is_dir():
            continue
        if not re.fullmatch(r"[0-9a-f]{8}", d.name):
            continue
        try:
            age = now - d.stat().st_mtime
        except OSError:
            continue
        if age < ttl_seconds:
            continue

        try:
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        except OSError:
            size = 0

        try:
            shutil.rmtree(d, ignore_errors=False)
            removed += 1
            reclaimed_bytes += size
        except Exception as e:  # noqa: BLE001
            print(f"[CLEANUP] Nie udalo sie usunac {d}: {e}")

    if removed:
        reclaimed_gb = reclaimed_bytes / (1024 ** 3)
        print(f"[CLEANUP] Usunieto {removed} starych zadan z katalogu work (odzyskano ~{reclaimed_gb:.2f} GB)")


def _preset_path(name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", (name or "").strip())
    safe = safe.strip("._-")
    if not safe:
        raise ValueError("Nazwa presetu jest pusta lub zawiera tylko niedozwolone znaki.")
    return PRESETS_DIR / f"{safe}.json"


def hex_to_ass(hex_color: str, default: str) -> str:
    """Konwersja koloru z <input type=color> (#rrggbb) na format ASS (&H00BBGGRR)."""
    if not hex_color:
        return default
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return default
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b}{g}{r}".upper()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/presets", methods=["GET"])
def list_presets():
    presets = sorted(p.stem for p in PRESETS_DIR.glob("*.json") if p.is_file())
    return jsonify({"presets": presets})


@app.route("/presets/<name>", methods=["GET"])
def load_preset(name):
    try:
        path = _preset_path(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    if not path.exists():
        return jsonify({"error": "Nie znaleziono presetu."}), 404

    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Nie udalo sie odczytac presetu: {e}"}), 500

    return jsonify({"name": path.stem, "values": values})


@app.route("/presets", methods=["POST"])
def save_preset():
    payload = request.get_json(silent=True) or {}
    name = payload.get("name")
    values = payload.get("values")

    if not isinstance(values, dict):
        return jsonify({"error": "Niepoprawny format danych presetu."}), 400

    try:
        path = _preset_path(name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        path.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Nie udalo sie zapisac presetu: {e}"}), 500

    return jsonify({"ok": True, "name": path.stem})


@app.route("/generate", methods=["POST"])
def generate():
    if "audio" not in request.files or request.files["audio"].filename == "":
        return jsonify({"error": "Nie wybrano pliku audio."}), 400

    if not SCRIPT_PATH.exists():
        return jsonify({"error": f"Nie znaleziono make_lyrics.py obok gui.py ({SCRIPT_PATH})"}), 500

    job_id = uuid.uuid4().hex[:8]
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    audio_file = request.files["audio"]
    audio_path = job_dir / audio_file.filename
    audio_file.save(audio_path)

    output_path = job_dir / "napisy.mov"
    timings_json_path = job_dir / "timings_report.json"
    form = request.form

    preview_mode = _to_bool(form.get("preview_mode"))
    preview_url = None
    preview_mp4_path = None

    if preview_mode:
        duration_val = form.get("preview_duration_sec")
        try:
            preview_dur = float(duration_val) if duration_val not in (None, "") else 10.0
        except ValueError:
            preview_dur = 10.0
        preview_dur = max(3.0, min(30.0, preview_dur))

        audio_dur = _probe_audio_duration(audio_path)
        mode = (form.get("preview_start_mode") or "middle").strip().lower()
        if mode == "manual":
            try:
                requested = float(form.get("preview_start_sec") or 0)
            except ValueError:
                requested = 0.0
            start_sec = max(0.0, requested)
        else:
            start_sec = max(0.0, (audio_dur - preview_dur) / 2.0)

        if audio_dur > 0:
            start_sec = min(start_sec, max(0.0, audio_dur - preview_dur))

        clip_audio = job_dir / "preview_clip.wav"
        _build_preview_audio_clip(audio_path, clip_audio, start_sec=start_sec, duration_sec=preview_dur)
        audio_path = clip_audio
        preview_mp4_path = job_dir / "preview.mp4"
        preview_url = f"/preview/{job_id}"

    timings_file = request.files.get("timings_json")
    timings_in_path = None
    if timings_file and timings_file.filename:
        timings_in_path = job_dir / "timings_input.json"
        timings_file.save(timings_in_path)

    args = [
        sys.executable, "-u", str(SCRIPT_PATH),
        "--audio", str(audio_path),
        "--output", str(output_path),
    ]

    def add(flag, key):
        val = form.get(key)
        if val not in (None, ""):
            args.extend([flag, val])

    add("--width", "width")
    add("--height", "height")
    add("--fps", "fps")
    add("--model", "model")
    add("--device", "device")
    add("--language", "language")
    add("--font", "font")
    add("--fontsize", "fontsize")
    add("--alignment", "alignment")
    add("--margin-v", "margin_v")
    add("--max-words", "max_words")
    add("--lines-per-block", "lines_per_block")
    add("--block-gap", "block_gap")
    add("--pop-ms", "pop_ms")
    add("--sync-offset", "sync_offset")
    add("--tilt", "tilt")
    add("--tilt-x", "tilt_x")
    add("--tilt-y", "tilt_y")
    add("--dynamic-mode", "dynamic_mode")
    add("--glow-strength", "glow_strength")
    add("--wobble-amplitude", "wobble_amplitude")
    add("--wobble-speed", "wobble_speed")

    args.extend(["--timings-json-out", str(timings_json_path)])
    if timings_in_path is not None:
        args.extend(["--timings-json-in", str(timings_in_path)])

    # Tekst piosenki (opcjonalny) - podpowiedz dla Whispera + korekta pisowni.
    lyrics_text = form.get("lyrics_text")
    if lyrics_text and lyrics_text.strip():
        args.extend(["--lyrics-text", lyrics_text.strip()])

    args.extend(["--color", hex_to_ass(form.get("color"), "&H00FFFFFF")])
    args.extend(["--outline", hex_to_ass(form.get("outline"), "&H00000000")])
    args.extend(["--glow-color", hex_to_ass(form.get("glow_color"), "&H0000D7FF")])

    if form.get("no_audio") == "true":
        args.append("--no-audio")

    # Domyslnie napisy sa WIELKIMI LITERAMI; checkbox pozwala to wylaczyc.
    if form.get("caps") == "false":
        args.append("--no-caps")

    if form.get("random_tilt_lines") == "false":
        args.append("--no-random-tilt-lines")

    if form.get("glow") == "true":
        args.append("--glow")

    if form.get("wobble") == "false":
        args.append("--no-wobble")

    # VAD domyslnie WYLACZONY w skrypcie (patrz komentarz w make_lyrics.py) -
    # dobre dla spiewu/rapu z muzyka. Zaznaczenie checkboxa w GUI wlacza go
    # z powrotem, dla nagran czystej mowy bez podkladu.
    if form.get("vad_filter") == "true":
        args.append("--vad-filter")

    q = queue.Queue()
    jobs[job_id] = {
        "queue": q,
        "output": output_path,
        "timings_json": timings_json_path,
        "done": False,
        "error": None,
        "is_preview": preview_mode,
        "preview_path": preview_mp4_path,
        "preview_url": preview_url,
    }

    def run():
        try:
            proc = subprocess.Popen(
                args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, cwd=str(BASE_DIR),
            )
            for line in proc.stdout:
                q.put(line.rstrip())
            proc.wait()
            if proc.returncode != 0:
                jobs[job_id]["error"] = f"Skrypt zakonczyl sie bledem (kod {proc.returncode})."
            elif jobs[job_id].get("is_preview") and jobs[job_id].get("preview_path"):
                _make_browser_preview(output_path, jobs[job_id]["preview_path"])
        except Exception as e:  # noqa: BLE001
            jobs[job_id]["error"] = str(e)
        jobs[job_id]["done"] = True
        q.put("__DONE__")

    threading.Thread(target=run, daemon=True).start()
    return jsonify({
        "job_id": job_id,
        "preview": preview_mode,
        "preview_url": preview_url,
        "timings_url": f"/timings/{job_id}",
    })


@app.route("/progress/<job_id>")
def progress(job_id):
    job = jobs.get(job_id)
    if not job:
        return "Nieznane zadanie", 404

    def stream():
        while True:
            line = job["queue"].get()
            if line == "__DONE__":
                if job["error"]:
                    yield f"data: {json.dumps({'type': 'error', 'message': job['error']})}\n\n"
                else:
                    yield f"data: {json.dumps({'type': 'done', 'job_id': job_id})}\n\n"
                break
            yield f"data: {json.dumps({'type': 'log', 'message': line})}\n\n"

    return Response(stream(), mimetype="text/event-stream")


@app.route("/download/<job_id>")
def download(job_id):
    job = jobs.get(job_id)
    if not job:
        return "Nieznane zadanie.", 404
    # FIX: poprzednio ta funkcja sprawdzala tylko Path(job["output"]).exists().
    # ffmpeg tworzy plik wyjsciowy na starcie i dopisuje do niego w trakcie
    # renderu, wiec "plik istnieje" nie znaczy "plik jest kompletny". Jesli
    # ktos odpalil /download zanim SSE wyslalo zdarzenie "done" (np. wpisal
    # URL recznie, odswiezyl karte, albo zadanie zostalo przerwane w polowie),
    # dostawal uszkodzony/obciety plik .mov bez zadnej informacji o bledzie.
    if not job["done"]:
        return "Renderowanie jeszcze trwa - poczekaj na zakonczenie.", 425  # 425 Too Early
    if job["error"]:
        return f"Zadanie zakonczylo sie bledem: {job['error']}", 409
    if not Path(job["output"]).exists():
        return "Plik nie istnieje (mozliwe ze render sie nie powiodl).", 404
    return send_file(job["output"], as_attachment=True, download_name="napisy.mov")


@app.route("/preview/<job_id>")
def preview(job_id):
    job = jobs.get(job_id)
    if not job:
        return "Nieznane zadanie.", 404
    if not job.get("is_preview"):
        return "To zadanie nie jest podgladem.", 404
    if not job["done"]:
        return "Podglad jeszcze sie renderuje.", 425
    if job["error"]:
        return f"Zadanie zakonczylo sie bledem: {job['error']}", 409
    p = job.get("preview_path")
    if not p or not Path(p).exists():
        return "Brak pliku podgladu.", 404
    return send_file(p, mimetype="video/mp4")


@app.route("/timings/<job_id>")
def timings(job_id):
    job = jobs.get(job_id)
    if not job:
        return "Nieznane zadanie.", 404
    if not job["done"]:
        return "Renderowanie jeszcze trwa - raport timingu bedzie dostepny po zakonczeniu.", 425
    if job["error"]:
        return f"Zadanie zakonczylo sie bledem: {job['error']}", 409

    p = job.get("timings_json")
    if not p or not Path(p).exists():
        return "Brak raportu timingu.", 404

    return send_file(p, as_attachment=True, download_name="timing_korekty.json", mimetype="application/json")


if __name__ == "__main__":
    cleanup_old_work_dirs()
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
