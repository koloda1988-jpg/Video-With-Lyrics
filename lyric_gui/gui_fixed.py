#!/usr/bin/env python3
"""
gui.py - lokalny interfejs graficzny (przegladarkowy) do make_lyrics.py
(wersja poprawiona po testach QA - patrz RAPORT_TESTOW_V2.md)

URUCHOMIENIE (Windows):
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
import subprocess
import sys
import threading
import uuid
import webbrowser
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file

BASE_DIR = Path(__file__).parent.resolve()
WORK_DIR = BASE_DIR / "work"
WORK_DIR.mkdir(exist_ok=True)
SCRIPT_PATH = BASE_DIR / "make_lyrics.py"

app = Flask(__name__)
jobs = {}  # job_id -> dict(queue, output, done, error)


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

    args = [
        sys.executable, "-u", str(SCRIPT_PATH),
        "--audio", str(audio_path),
        "--output", str(output_path),
    ]

    form = request.form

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
    add("--pop-ms", "pop_ms")
    add("--tilt", "tilt")

    # Tekst piosenki (opcjonalny) - podpowiedz dla Whispera + korekta pisowni.
    lyrics_text = form.get("lyrics_text")
    if lyrics_text and lyrics_text.strip():
        args.extend(["--lyrics-text", lyrics_text.strip()])

    args.extend(["--color", hex_to_ass(form.get("color"), "&H00FFFFFF")])
    args.extend(["--outline", hex_to_ass(form.get("outline"), "&H00000000")])

    if form.get("no_audio") == "true":
        args.append("--no-audio")

    q = queue.Queue()
    jobs[job_id] = {"queue": q, "output": output_path, "done": False, "error": None}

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
        except Exception as e:  # noqa: BLE001
            jobs[job_id]["error"] = str(e)
        jobs[job_id]["done"] = True
        q.put("__DONE__")

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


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


if __name__ == "__main__":
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
