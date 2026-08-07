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
    1) Python 3.10+         https://www.python.org/downloads/
    2) ffmpeg w PATH        https://www.gyan.dev/ffmpeg/builds/  (paczka "full")
    3) pip install faster-whisper

UŻYCIE:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov

    # bez GPU (wolniej, ale zawsze zadziała):
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --device cpu

    # inny język / mocniejszy model transkrypcji:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --model medium --language pl
"""

from __future__ import annotations  # pozwala uzywac `str | None` takze na Pythonie < 3.10

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def fail(msg: str, code: int = 1):
    """Odpowiednik sys.exit(), ale konczy proces przez os._exit() zamiast
    normalnego wyjscia z interpretera Pythona.

    FIX: na Windowsie, po zaladowaniu modelu Whisper na GPU (device=cuda),
    zwykle sys.exit()/normalne zakonczenie programu potrafi rozbic caly
    proces przy sprzataniu kontekstu CUDA w ctranslate2 - obserwowany kod
    wyjscia to 3221226505 (0xC0000409, STATUS_STACK_BUFFER_OVERRUN), mimo
    ze nasz komunikat bledu zdazyl sie juz poprawnie wypisac. os._exit()
    pomija to sprzatanie (destruktory/atexit) i konczy proces natychmiast
    z kodem, ktory sami ustalamy - dzieki temu np. webui_server.py dostaje
    czysty kod 1 zamiast losowego kodu awarii.
    """
    print(msg)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


# ---------------------------------------------------------------------------
# 1. Transkrypcja audio -> lista słów z dokładnymi znacznikami czasu
# ---------------------------------------------------------------------------
def transcribe(audio_path: str, model_size: str, device: str, language: str | None):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        fail(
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
        # FIX: wymuszony --language, ktory nie zgadza sie z faktycznym jezykiem
        # nagrania, to najczestsza przyczyna zera wykrytych slow (Whisper
        # zmuszony do dekodowania np. angielskiej piosenki jako polski
        # zapetla sie/halucynuje i finalnie nic sensownego nie zostaje).
        # Potwierdzone empirycznie: to samo audio z --language auto/en dawalo
        # normalna transkrypcje, z --language pl (gdy realny jezyk to en) - 0 slow.
        hint = ""
        if language:
            hint = (
                f"\nWskazowka: wymuszasz jezyk '{language}'. Jesli audio jest w innym "
                f"jezyku (albo to spiew/rap z mocnymi efektami), Whisper moze sie "
                f"'zapetlic' i nie zwrocic ani jednego slowa. Sprobuj --language auto "
                f"(automatyczne wykrywanie) albo popraw kod jezyka."
            )
        fail(f"Nie udalo sie wykryc zadnych slow w audio (sprawdz plik wejsciowy).{hint}")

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


def _anchor_and_final_xy(alignment, width, height, margin_v):
    """Wyznacza punkt zakotwiczenia (an) i finalna pozycje (x,y) w przestrzeni
    PlayResX/Y, odpowiadajaca temu, co i tak zrobilby libass przez
    Alignment+MarginV w stylu - potrzebne, zeby animacje \\move/\\pos
    (uzywane w wariantach slide-in) ladowaly linijke dokladnie tam, gdzie
    stalaby normalnie linijka bez animacji pozycji."""
    x = width / 2
    if alignment == 8:      # gora-srodek
        y = margin_v
    elif alignment == 5:    # srodek ekranu
        y = height / 2
    else:                   # 2 = dol-srodek (domyslne) i fallback dla innych wartosci
        y = height - margin_v
    return alignment, x, y


def _dynamic_fontsize(text, base_fontsize):
    """Skaluje fontsize w gore dla krotkich linijek (pojedyncze slowo ma
    wypelniac kadr, tak jak w referencyjnych generatorach typu
    makelyricvideo.com), w dol dla dluzszych fraz."""
    n = len(text)
    if n <= 6:
        mult = 1.8
    elif n <= 12:
        mult = 1.4
    elif n <= 20:
        mult = 1.15
    else:
        mult = 0.95
    return round(base_fontsize * mult)


def build_ass(chunks, width, height, fontname, fontsize, color, outline_color,
              alignment, margin_v, pop_ms, hold_tail, uppercase=True, anim="mixed"):
    """Buduje plik napisów .ass.

    anim="pop"   - stary, pojedynczy styl: cala linijka statyczna, kazde
                   slowo w niej ma wlasny efekt 'pop-in' (skala + zanik).
    anim="mixed" - kazda linijka losowo dostaje jeden z 4 wariantow wejscia
                   (pop-in / wjazd z lewej / z gory / z dolu), tak jak w
                   referencyjnych generatorach (rozne animacje na przemian),
                   plus dynamiczny fontsize (krotsze linijki = wiekszy tekst).
    """
    import random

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

    an, final_x, final_y = _anchor_and_final_xy(alignment, width, height, margin_v)
    slide_x = width * 0.35
    slide_y = height * 0.35
    anim_choices = ["pop", "left", "top", "bottom"]

    lines = []
    for idx, chunk in enumerate(chunks):
        chunk_start = chunk[0]["start"]
        chunk_end = chunk[-1]["end"] + hold_tail

        # FIX: nie pozwalaj "ogonowi" linijki (hold_tail) nachodzic na poczatek
        # nastepnej linijki - inaczej dwie linie napisow renderuja sie jednoczesnie
        # nalozone na siebie (ten sam Alignment/MarginV = brak automatycznego odsuniecia).
        if idx + 1 < len(chunks):
            next_start = chunks[idx + 1][0]["start"]
            if chunk_end > next_start:
                chunk_end = max(chunk_start, next_start - 0.01)

        chunk_text = " ".join(w["text"] for w in chunk)
        if uppercase:
            chunk_text = chunk_text.upper()
        line_fontsize = _dynamic_fontsize(chunk_text, fontsize)

        style_choice = "pop" if anim == "pop" else random.choice(anim_choices)
        slide_ms = max(pop_ms * 2, 220)

        if style_choice == "pop":
            # Stary styl: cala linijka stoi w miejscu, kazde slowo osobno
            # "wskakuje" (alpha+skala) dokladnie w momencie, gdy pada w wokalu.
            parts = []
            for w in chunk:
                word = w["text"].upper() if uppercase else w["text"]
                rel_start_ms = max(0, int((w["start"] - chunk_start) * 1000))
                rel_pop_end_ms = rel_start_ms + pop_ms
                tag = (
                    f"{{\\an{an}\\pos({final_x:.0f},{final_y:.0f})\\fs{line_fontsize}"
                    f"\\alpha&HFF&\\fscx55\\fscy55"
                    f"\\t({rel_start_ms},{rel_pop_end_ms},\\alpha&H00&\\fscx100\\fscy100)}}"
                )
                parts.append(tag + word)
            text = " ".join(parts)
        else:
            # Nowe warianty: cala linijka "wjezdza" z lewej/gory/dolu i jednoczesnie
            # pojawia sie z zanikiem (\move + \t alpha na calym tekscie linii).
            if style_choice == "left":
                start_x, start_y = final_x - slide_x, final_y
            elif style_choice == "top":
                start_x, start_y = final_x, final_y - slide_y
            else:  # bottom
                start_x, start_y = final_x, final_y + slide_y

            tag = (
                f"{{\\an{an}\\fs{line_fontsize}\\alpha&HFF&"
                f"\\move({start_x:.0f},{start_y:.0f},{final_x:.0f},{final_y:.0f},0,{slide_ms})"
                f"\\t(0,{slide_ms},\\alpha&H00&)}}"
            )
            text = tag + chunk_text

        lines.append(
            f"Dialogue: 0,{ass_time(chunk_start)},{ass_time(chunk_end)},Word,,0,0,0,,{text}"
        )

    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. Render ffmpegiem: przezroczyste tlo + napisy -> ProRes 4444 (alpha)
# ---------------------------------------------------------------------------
def _ffmpeg_escape_path(p: str) -> str:
    """Przygotowuje sciezke do wstawienia jako wartosc filtra ffmpeg (np. ass=...).
    Escapuje backslashe/dwukropki (dysk Windows) oraz apostrofy.
    UWAGA: apostrofy w sciezce sa notorycznie zawodne w filtrze ass/subtitles
    (patrz komentarz w render_video) - dlatego plik .ass jest zapisywany
    w bezpiecznym katalogu tymczasowym zamiast bezposrednio przy audio/output.
    """
    p = str(Path(p).resolve()).replace("\\", "/")
    p = p.replace(":", "\\:")
    p = p.replace("'", r"'\''")
    return p


def render_video(ass_path, audio_path, output_path, width, height, fps, keep_audio):
    # UWAGA: tutaj celowo zwykly sys.exit() (nie fail()/os._exit()) - te sciezki
    # bledu nie maja nic wspolnego z aktywnym kontekstem CUDA/Whisper, wiec nie
    # ryzykuja crasha przy zamykaniu, a sys.exit() pozwala normalnie odpalic
    # blok finally w main() (kopiowanie .ass, sprzatanie katalogu tymczasowego).
    if shutil.which("ffmpeg") is None:
        sys.exit(
            "Nie znaleziono ffmpeg w PATH.\n"
            "Pobierz: https://www.gyan.dev/ffmpeg/builds/ (paczka 'full')\n"
            "i dodaj folder bin do zmiennej PATH w Windows."
        )

    ass_path_ff = _ffmpeg_escape_path(ass_path)

    # FIX: yuva420p -> yuva444p, zeby nie podpróbkowywac (chroma subsampling)
    # ostrej krawedzi zielony/biale-napisy PRZED colorkey - subsampling
    # "rozmadla" kolor ziel. tla w piksele przejsciowe i colorkey nie jest w stanie
    # go w pelni wyciac, co widac jako zielone obwodki wokol liter po nalozeniu
    # na inne tlo w DaVinci. Dodatkowo despill usuwa resztki zielonego spilla
    # na czesciowo przezroczystych pikselach brzegowych.
    # UWAGA: "expand" MUSI zostac 0 - przy expand>0 filtr despill zaczyna
    # przyciemniac kanal G takze na w pelni nieprzezroczystych, bialych
    # pikselach tekstu (bialy -> rozowy/magenta), co sprawdzilem empirycznie.
    # mix=0.5, expand=0 usuwa 100% zmierzonego zielonego poswiaty na krawedziach
    # bez zadnego wplywu na kolor samego tekstu.
    vf = (
        f"format=yuva444p,ass='{ass_path_ff}',"
        f"colorkey=0x00FF00:0.30:0.05,"
        f"despill=type=green:mix=0.5:expand=0"
    )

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
        if dur.returncode != 0 or not dur.stdout.strip():
            sys.exit(
                "Nie udalo sie odczytac dlugosci pliku audio przez ffprobe.\n"
                f"stderr ffprobe: {dur.stderr.strip()}"
            )
        try:
            seconds = float(dur.stdout.strip())
        except ValueError:
            sys.exit(f"Niepoprawna dlugosc audio zwrocona przez ffprobe: {dur.stdout!r}")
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
        # FIX: nie zostawiaj po sobie 0-bajtowego / niepelnego pliku wyjsciowego
        try:
            out = Path(output_path)
            if out.exists() and out.stat().st_size == 0:
                out.unlink()
        except OSError:
            pass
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
    p.add_argument("--alignment", type=int, default=2, help="Pozycja ASS: 2=dol-srodek, 5=srodek ekranu, 8=gora-srodek")
    p.add_argument("--margin-v", type=int, default=140, help="Margines pionowy od dolu/gory (px)")
    p.add_argument("--max-words", type=int, default=2,
                   help="Ile slow max w jednej linijce (domyslnie 2 - krotsze, bardziej dynamiczne linijki)")
    p.add_argument("--pause-gap", type=float, default=0.7,
                   help="Pauza (sek) miedzy slowami, ktora wymusza nowa linijke (domyslnie 0.7)")
    p.add_argument("--pop-ms", type=int, default=150, help="Czas trwania animacji pop-in (ms)")
    p.add_argument("--hold-tail", type=float, default=0.25,
                   help="Ile sekund linijka zostaje na ekranie po ostatnim slowie (domyslnie 0.25)")
    p.add_argument("--anim", choices=["mixed", "pop"], default="mixed",
                   help="mixed=losowe warianty wejscia (pop-in/z lewej/z gory/z dolu) + dynamiczny "
                        "fontsize jak w referencyjnych generatorach (domyslne); "
                        "pop=stary, pojedynczy styl pop-in dla calego pliku")
    p.add_argument("--uppercase", dest="uppercase", action="store_true", default=True,
                   help="Wymus WIELKIE LITERY w napisach (domyslnie wlaczone)")
    p.add_argument("--no-uppercase", dest="uppercase", action="store_false",
                   help="Zachowaj oryginalna wielkosc liter z transkrypcji")
    p.add_argument("--no-audio", action="store_true", help="Nie dolaczaj sciezki audio do wyniku (samo wideo)")
    p.add_argument("--keep-ass", action="store_true", help="Zachowaj wygenerowany plik .ass do podejrzenia/edycji")
    args = p.parse_args()

    audio_path = str(Path(args.audio).resolve())
    if not Path(audio_path).exists():
        sys.exit(f"Nie znaleziono pliku audio: {audio_path}")

    language = None if args.language.lower() == "auto" else args.language

    words = transcribe(audio_path, args.model, args.device, language)

    print("[2/3] Budowanie animowanych napisow (.ass)...")
    chunks = group_words(words, max_words=args.max_words, pause_gap=args.pause_gap)
    ass_content = build_ass(
        chunks, args.width, args.height, args.font, args.fontsize,
        args.color, args.outline, args.alignment, args.margin_v,
        args.pop_ms, hold_tail=args.hold_tail,
        uppercase=args.uppercase, anim=args.anim,
    )

    # FIX: plik .ass do renderu piszemy w katalogu tymczasowym o "bezpiecznej"
    # nazwie (bez spacji/apostrofow/przecinkow), bo sciezka wstawiana jest
    # bezposrednio w string filtra ffmpeg (ass='...') i apostrofy/przecinki
    # w realnej sciezce uzytkownika potrafia zlamac parsowanie filtergraphu
    # (potwierdzone w testach) nawet po escapowaniu.
    tmp_dir = Path(tempfile.mkdtemp(prefix="make_lyrics_"))
    tmp_ass_path = tmp_dir / "subtitles.ass"
    tmp_ass_path.write_text(ass_content, encoding="utf-8")

    final_ass_path = Path(args.output).with_suffix(".ass")

    try:
        render_video(
            str(tmp_ass_path), audio_path, args.output,
            args.width, args.height, args.fps,
            keep_audio=not args.no_audio,
        )
    finally:
        if args.keep_ass:
            try:
                shutil.copyfile(tmp_ass_path, final_ass_path)
            except OSError as e:
                print(f"Uwaga: nie udalo sie zapisac {final_ass_path}: {e}")
        try:
            shutil.rmtree(tmp_dir)
        except OSError as e:
            print(f"Uwaga: nie udalo sie usunac katalogu tymczasowego {tmp_dir}: {e}")


if __name__ == "__main__":
    main()
