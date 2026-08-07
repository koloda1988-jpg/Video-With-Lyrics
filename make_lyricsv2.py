#!/usr/bin/env python3
"""
make_lyrics.py
Generuje animowany, "dynamiczny" teledysk lyric-video z samego audio:
- transkrybuje wokal (faster-whisper, lokalnie, offline)
- buduje napisy ASS z animacją "pop-in" słowo po słowie (+ opcjonalny stały
  kąt przechylenia całej linijki, jak w stylu "diagonal lyric video")
- renderuje je ffmpegiem na W PEŁNI PRZEZROCZYSTYM tle, bez żadnych
  kolorowych prześwitów na krawędziach (technika: dwuprzebiegowa maska
  luminancji, nie zwykły green-screen key) -> ProRes 4444 + kanał alfa

Wynikowy plik .mov wrzucasz do DaVinci Resolve na osobny track NAD swoim
obrazkiem/tłem - napisy będą widoczne, tło przezroczyste.

WYMAGANIA (Windows):
    1) Python 3.9+          https://www.python.org/downloads/
    2) ffmpeg w PATH        https://www.gyan.dev/ffmpeg/builds/  (paczka "full")
    3) pip install faster-whisper

UŻYCIE:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov

    # przechylone linijki, jak w "diagonal" lyric video:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --tilt 8 --font Anton --max-words 7

    # bez GPU (wolniej, ale zawsze zadziała):
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --device cpu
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
              alignment, margin_v, pop_ms, hold_tail, tilt=0, matte=False):
    """Buduje plik napisow .ass. Kazde slowo w linii ma wlasny efekt
    'pop-in' (skala + zanik), odpalany dokladnie w momencie, gdy pada w wokalu.
    Cala linijka moze byc dodatkowo na stale przechylona o `tilt` stopni
    (styl 'diagonal lyric video').

    matte=True: wymusza pelny bialy fill + bialy outline (ignorujac
    parametry color/outline) - uzywane do wygenerowania maski alfa w
    render_video(), nie do wyswietlania."""

    if matte:
        color = "&H00FFFFFF"
        outline_color = "&H00FFFFFF"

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
        # Staly kat przechylenia calej linijki - ustawiony raz na poczatku
        # tekstu, obowiazuje do konca linii (dopoki nic go nie nadpisze).
        if tilt:
            parts.append(f"{{\\frz{tilt}}}")

        for w in chunk:
            rel_start_ms = max(0, int((w["start"] - chunk_start) * 1000))
            rel_pop_end_ms = rel_start_ms + pop_ms
            # Stan poczatkowy: male i przezroczyste -> animacja \t do pelnego rozmiaru/widocznosci
            tag = (
                f"{{\\alpha&HFF&\\fscx55\\fscy55"
                f"\\t({rel_start_ms},{rel_pop_end_ms},\\alpha&H00&\\fscx100\\fscy100)}}"
            )
            parts.append(tag + w["text"])

        text = " ".join(parts)
        lines.append(
            f"Dialogue: 0,{ass_time(chunk_start)},{ass_time(chunk_end)},Word,,0,0,0,,{text}"
        )

    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. Render ffmpegiem: dwuprzebiegowa maska luminancji -> czysta alfa
#    (bez kolorowych prazkow, ktore daje zwykly green-screen colorkey)
# ---------------------------------------------------------------------------
def _ff_path(p: str) -> str:
    """Escapowanie sciezki pod filtr ass= w ffmpeg (dziala tez na Windows)."""
    return str(Path(p).resolve()).replace("\\", "/").replace(":", "\\:")


def render_video(display_ass, matte_ass, audio_path, output_path,
                  width, height, fps, keep_audio):
    if shutil.which("ffmpeg") is None:
        sys.exit(
            "Nie znaleziono ffmpeg w PATH.\n"
            "Pobierz: https://www.gyan.dev/ffmpeg/builds/ (paczka 'full')\n"
            "i dodaj folder bin do zmiennej PATH w Windows."
        )

    work_dir = Path(output_path).parent
    display_video = work_dir / "_pass_display.mp4"
    matte_video = work_dir / "_pass_matte.mp4"

    if keep_audio:
        dur_source = ["-i", audio_path]
        dur = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", audio_path],
            capture_output=True, text=True
        )
        seconds = float(dur.stdout.strip())
    else:
        dur = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", audio_path],
            capture_output=True, text=True
        )
        seconds = float(dur.stdout.strip())

    def render_pass(ass_path, out_path):
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r={fps}",
            "-t", str(seconds),
            "-vf", f"ass='{_ff_path(ass_path)}'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stderr[-3000:])
            sys.exit(f"Render nie powiodl sie ({out_path.name}) - patrz log ffmpeg powyzej.")

    print("[3/4] Renderowanie warstwy tekstu...")
    render_pass(display_ass, display_video)
    print("[4/4] Renderowanie maski przezroczystosci i laczenie...")
    render_pass(matte_ass, matte_video)

    # Laczenie: RGB z warstwy "display", alfa z jasnosci warstwy "matte".
    # Dzieki temu krawedzie liter sa czyste - bez zielonych/kolorowych
    # przebarwien typowych dla zwyklego chroma-key.
    merge_cmd = [
        "ffmpeg", "-y",
        "-i", str(display_video),
        "-i", str(matte_video),
    ]
    if keep_audio:
        merge_cmd += ["-i", audio_path]

    filter_complex = "[1:v]format=gray[a];[0:v][a]alphamerge,format=yuva444p10le[outv]"
    merge_cmd += ["-filter_complex", filter_complex, "-map", "[outv]"]
    if keep_audio:
        merge_cmd += ["-map", "2:a", "-c:a", "pcm_s16le", "-shortest"]
    merge_cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", str(output_path)]

    result = subprocess.run(merge_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-3000:])
        sys.exit("Laczenie warstw nie powiodlo sie - patrz log ffmpeg powyzej.")

    for tmp in (display_video, matte_video):
        try:
            tmp.unlink()
        except OSError:
            pass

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
    p.add_argument("--font", default="Arial Black", help="Nazwa fontu zainstalowanego w Windows (np. Anton, Impact, Bebas Neue)")
    p.add_argument("--fontsize", type=int, default=100)
    p.add_argument("--color", default="&H00FFFFFF", help="Kolor tekstu ASS (BGR), domyslnie bialy")
    p.add_argument("--outline", default="&H00000000", help="Kolor obrysu ASS (BGR), domyslnie czarny")
    p.add_argument("--alignment", type=int, default=2, help="Pozycja ASS: 2=dol-srodek, 5=srodek ekranu")
    p.add_argument("--margin-v", type=int, default=140, help="Margines pionowy od dolu/gory (px)")
    p.add_argument("--max-words", type=int, default=4, help="Ile slow max w jednej linijce")
    p.add_argument("--pop-ms", type=int, default=150, help="Czas trwania animacji pop-in (ms)")
    p.add_argument("--tilt", type=float, default=0, help="Staly kat przechylenia calej linijki w stopniach (np. 8 lub -8), styl 'diagonal lyric video'")
    p.add_argument("--no-audio", action="store_true", help="Nie dolaczaj sciezki audio do wyniku (samo wideo)")
    p.add_argument("--keep-ass", action="store_true", help="Zachowaj wygenerowane pliki .ass do podejrzenia/edycji")
    args = p.parse_args()

    audio_path = str(Path(args.audio).resolve())
    if not Path(audio_path).exists():
        sys.exit(f"Nie znaleziono pliku audio: {audio_path}")

    language = None if args.language.lower() == "auto" else args.language

    words = transcribe(audio_path, args.model, args.device, language)

    print("[2/4] Budowanie animowanych napisow (.ass)...")
    chunks = group_words(words, max_words=args.max_words)

    common = dict(
        chunks=chunks, width=args.width, height=args.height,
        fontname=args.font, fontsize=args.fontsize,
        alignment=args.alignment, margin_v=args.margin_v,
        pop_ms=args.pop_ms, hold_tail=0.25, tilt=args.tilt,
    )
    display_content = build_ass(color=args.color, outline_color=args.outline, matte=False, **common)
    matte_content = build_ass(color=args.color, outline_color=args.outline, matte=True, **common)

    display_ass_path = str(Path(args.output).with_suffix("")) + "_display.ass"
    matte_ass_path = str(Path(args.output).with_suffix("")) + "_matte.ass"
    Path(display_ass_path).write_text(display_content, encoding="utf-8")
    Path(matte_ass_path).write_text(matte_content, encoding="utf-8")

    render_video(
        display_ass_path, matte_ass_path, audio_path, args.output,
        args.width, args.height, args.fps,
        keep_audio=not args.no_audio,
    )

    if not args.keep_ass:
        for path in (display_ass_path, matte_ass_path):
            try:
                Path(path).unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
