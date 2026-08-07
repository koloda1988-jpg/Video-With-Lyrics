#!/usr/bin/env python3
"""
make_lyrics.py
Generuje animowany, "dynamiczny" teledysk lyric-video z samego audio:
- transkrybuje wokal (faster-whisper, lokalnie, offline)
- buduje napisy ASS z animacją "pop-in" słowo po słowie
- renderuje je ffmpegiem na W PEŁNI PRZEZROCZYSTYM tle (ProRes 4444 + kanał alfa)

Wynikowy plik .mov wrzucasz do DaVinci Resolve na osobny track NAD swoim
obrazkiem/tłem - napisy będą widoczne, tło przezroczyste.

WYMAGANIA (Windows):
    1) Python 3.9+          https://www.python.org/downloads/
    2) ffmpeg w PATH        https://www.gyan.dev/ffmpeg/builds/  (paczka "full")
    3) pip install faster-whisper

UŻYCIE:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov

    # bez GPU (wolniej, ale zawsze zadziała):
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --device cpu

    # inny język / mocniejszy model transkrypcji:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --model medium --language pl
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Transkrypcja audio -> lista słów z dokładnymi znacznikami czasu
# ---------------------------------------------------------------------------
def transcribe(audio_path: str, model_size: str, device: str, language: str | None):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit(
            "Brak biblioteki faster-whisper.\n"
            "Zainstaluj: pip install faster-whisper"
        )

    compute_type = "float16" if device == "cuda" else "int8"
    print(f"[1/3] Ladowanie modelu Whisper '{model_size}' (device={device})...")
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        if device == "cuda":
            print(f"  GPU niedostepne ({e}), przelaczam na CPU...")
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
        else:
            raise

    print("[1/3] Transkrypcja audio (moze chwile potrwac)...")
    segments, info = model.transcribe(
        audio_path,
        language=language,
        word_timestamps=True,
        vad_filter=True,  # wycina ciszę / instrumentalne przerwy
    )

    words = []
    for seg in segments:
        for w in seg.words:
            text = w.word.strip()
            if text:
                words.append({"text": text, "start": w.start, "end": w.end})

    if not words:
        sys.exit("Nie udalo sie wykryc zadnych slow w audio (sprawdz plik wejsciowy).")

    print(f"      Wykryty jezyk: {info.language} | slow: {len(words)}")
    return words


# ---------------------------------------------------------------------------
# 2. Grupowanie słów w krótkie "linijki" + budowa pliku .ass z animacją
# ---------------------------------------------------------------------------
def group_words(words, max_words=4, pause_gap=0.7):
    """Dzieli słowa na krótkie chunki (linijki) po max_words słów,
    albo wcześniej, jeśli między słowami jest wyraźna pauza (pause_gap sek)."""
    chunks, current = [], []
    for i, w in enumerate(words):
        if current:
            gap = w["start"] - current[-1]["end"]
            if gap > pause_gap or len(current) >= max_words:
                chunks.append(current)
                current = []
        current.append(w)
    if current:
        chunks.append(current)
    return chunks


def ass_time(t: float) -> str:
    """Sekundy -> format czasu ASS: H:MM:SS.cc"""
    if t < 0:
        t = 0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def build_ass(chunks, width, height, fontname, fontsize, color, outline_color,
              alignment, margin_v, pop_ms, hold_tail):
    """Buduje plik napisów .ass. Każde słowo w linii ma własny efekt
    'pop-in' (skala + zanik), odpalany dokladnie w momencie, gdy pada w wokalu."""

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,{fontname},{fontsize},{color},&H000000FF,{outline_color},&H00000000,-1,0,0,0,100,100,0,0,1,6,0,{alignment},80,80,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = []
    for chunk in chunks:
        chunk_start = chunk[0]["start"]
        chunk_end = chunk[-1]["end"] + hold_tail

        parts = []
        for w in chunk:
            rel_start_ms = max(0, int((w["start"] - chunk_start) * 1000))
            rel_pop_end_ms = rel_start_ms + pop_ms
            # Stan poczatkowy: male i przezroczyste -> animacja \t do pelnego rozmiaru/widocznosci
            tag = (
                f"{{\\alpha&HFF&\\fscx55\\fscy55"
                f"\\t({rel_start_ms},{rel_pop_end_ms},\\alpha&H00&\\fscx100\\fscy100)}}"
            )
            parts.append(tag + w["text"])

        text = r"\N".join(parts) if False else " ".join(parts)  # jedna linia, slowa obok siebie
        lines.append(
            f"Dialogue: 0,{ass_time(chunk_start)},{ass_time(chunk_end)},Word,,0,0,0,,{text}"
        )

    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. Render ffmpegiem: przezroczyste tlo + napisy -> ProRes 4444 (alpha)
# ---------------------------------------------------------------------------
def render_video(ass_path, audio_path, output_path, width, height, fps, keep_audio):
    if shutil.which("ffmpeg") is None:
        sys.exit(
            "Nie znaleziono ffmpeg w PATH.\n"
            "Pobierz: https://www.gyan.dev/ffmpeg/builds/ (paczka 'full')\n"
            "i dodaj folder bin do zmiennej PATH w Windows."
        )

    ass_path_ff = str(Path(ass_path).resolve()).replace("\\", "/").replace(":", "\\:")

    vf = f"format=yuva420p,ass='{ass_path_ff}',colorkey=0x00FF00:0.30:0.05"

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=0x00FF00:s={width}x{height}:r={fps}",
    ]
    if keep_audio:
        cmd += ["-i", audio_path, "-shortest"]
    else:
        # dlugosc video = dlugosc audio, ale bez dolaczania sciezki dzwiekowej do wyniku
        dur = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", audio_path],
            capture_output=True, text=True
        )
        seconds = float(dur.stdout.strip())
        cmd += ["-t", str(seconds)]

    cmd += [
        "-vf", vf,
        "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
    ]
    if keep_audio:
        cmd += ["-c:a", "pcm_s16le"]
    cmd += [output_path]

    print("[3/3] Renderowanie w ffmpeg (ProRes 4444, kanal alfa)...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-3000:])
        sys.exit("Render nie powiodl sie - patrz log ffmpeg powyzej.")
    print(f"Gotowe -> {output_path}")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Generator dynamicznych napisow (lyric video) z przezroczystym tlem.")
    p.add_argument("--audio", required=True, help="Plik audio z wokalem (mp3/wav/...)")
    p.add_argument("--output", default="napisy.mov", help="Plik wyjsciowy .mov (domyslnie napisy.mov)")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--model", default="small", help="Model whisper: tiny/base/small/medium/large-v3")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--language", default="pl", help="Kod jezyka (pl, en...) lub 'auto'")
    p.add_argument("--font", default="Arial Black", help="Nazwa fontu zainstalowanego w Windows")
    p.add_argument("--fontsize", type=int, default=100)
    p.add_argument("--color", default="&H00FFFFFF", help="Kolor tekstu ASS (BGR), domyslnie biały")
    p.add_argument("--outline", default="&H00000000", help="Kolor obrysu ASS (BGR), domyslnie czarny")
    p.add_argument("--alignment", type=int, default=2, help="Pozycja ASS: 2=dol-srodek, 5=srodek ekranu")
    p.add_argument("--margin-v", type=int, default=140, help="Margines pionowy od dolu/gory (px)")
    p.add_argument("--max-words", type=int, default=4, help="Ile slow max w jednej linijce")
    p.add_argument("--pop-ms", type=int, default=150, help="Czas trwania animacji pop-in (ms)")
    p.add_argument("--no-audio", action="store_true", help="Nie dolaczaj sciezki audio do wyniku (samo wideo)")
    p.add_argument("--keep-ass", action="store_true", help="Zachowaj wygenerowany plik .ass do podejrzenia/edycji")
    args = p.parse_args()

    audio_path = str(Path(args.audio).resolve())
    if not Path(audio_path).exists():
        sys.exit(f"Nie znaleziono pliku audio: {audio_path}")

    language = None if args.language.lower() == "auto" else args.language

    words = transcribe(audio_path, args.model, args.device, language)

    print("[2/3] Budowanie animowanych napisow (.ass)...")
    chunks = group_words(words, max_words=args.max_words)
    ass_content = build_ass(
        chunks, args.width, args.height, args.font, args.fontsize,
        args.color, args.outline, args.alignment, args.margin_v,
        args.pop_ms, hold_tail=0.25,
    )

    ass_path = str(Path(args.output).with_suffix(".ass"))
    Path(ass_path).write_text(ass_content, encoding="utf-8")

    render_video(
        ass_path, audio_path, args.output,
        args.width, args.height, args.fps,
        keep_audio=not args.no_audio,
    )

    if not args.keep_ass:
        try:
            Path(ass_path).unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
