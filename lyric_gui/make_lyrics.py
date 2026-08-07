#!/usr/bin/env python3
"""
make_lyrics.py (v2, poprawiony po testach QA)
Generuje animowany, "dynamiczny" teledysk lyric-video z samego audio:
- transkrybuje wokal (faster-whisper, lokalnie, offline)
- opcjonalnie: podajesz tekst piosenki (--lyrics-file / --lyrics-text) -
  Whisper dostaje go jako podpowiedz (initial_prompt), a rozpoznane slowa
  sa dodatkowo dociagane do poprawnej pisowni z tekstu (bez ruszania
  znacznikow czasu, ktore i tak zna tylko Whisper)
- buduje napisy ASS z animacja "pop-in" slowo po slowie + opcjonalny staly
  kat przechylenia calej linijki (styl "diagonal lyric video")
- renderuje ffmpegiem na w pelni przezroczystym tle metoda dwuprzebiegowej
  maski luminancji (bez zielonych/kolorowych przeswitow typowych dla
  zwyklego green-screen + colorkey) -> ProRes 4444 z kanalem alfa

Wynikowy plik .mov wrzucasz do DaVinci Resolve na osobny track NAD swoim
obrazkiem/tlem - napisy beda widoczne, tlo przezroczyste.

WYMAGANIA (Windows):
    1) Python 3.9+          https://www.python.org/downloads/
    2) ffmpeg w PATH        https://www.gyan.dev/ffmpeg/builds/  (paczka "full")
    3) pip install faster-whisper

UZYCIE:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov

    # przechylone linijki, jak w "diagonal" lyric video:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --tilt 8 --font Anton --max-words 5

    # z tekstem piosenki jako podpowiedzia dla Whispera:
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --lyrics-file tekst.txt

    # bez GPU (wolniej, ale zawsze zadziala):
    python make_lyrics.py --audio piosenka.mp3 --output napisy.mov --device cpu

ZMIANY WZGLEDEM WERSJI TESTOWANEJ (patrz RAPORT_TESTOW_V2.md po szczegoly):
    - naprawiono nachodzace na siebie napisy przy dlugiej pauzie (hold_tail
      byl doklejany bez ograniczenia do startu nastepnej linijki)
    - naprawiono renderowanie gdy sciezka wyjsciowa zawiera apostrof (ffmpeg
      ass= filter renderuje teraz zawsze z bezpiecznego katalogu tymczasowego)
    - dodano prawdziwe sprzatanie plikow tymczasowych (try/finally) - dziala
      tez gdy render sie wywali w polowie, nie tylko przy pelnym sukcesie
    - usunieto martwy kod przy liczeniu dlugosci audio (dwie identyczne galezie)
    - zamieniono sys.exit() na kontrolowane wyjscie przez os._exit() PO
      zakonczeniu wszystkich finally - unika crashu ctranslate2/CUDA przy
      zamykaniu procesu na Windows (kod 0xC0000409), a mimo to sprzatanie
      plikow tymczasowych nadal dziala
    - domyslny font zmieniony na "Anton" (byl niezgodny z GUI i opisem)
    - dodano ostrzezenie gdy duzy --tilt jest laczony z dlugimi liniami
      (--max-words) - realne ryzyko wyjechania tekstu poza kadr
    - dodano lekkie auto-zmniejszanie fontsize dla dluzszych linijek
    - dodano --lyrics-file / --lyrics-text (podpowiedz dla Whispera + korekta
      pisowni po transkrypcji)
"""

import argparse
import difflib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


class UserError(Exception):
    """Bledy przeznaczone do pokazania uzytkownikowi bez pelnego tracebacka."""


# Cache zaladowanych modeli WhisperModel, kluczowany przez (model_size, device).
# Dwa powody:
# 1) Wydajnosc - ladowanie modelu (zwlaszcza large-v3) to kilka-kilkanascie
#    sekund; przy wielu wywolaniach w tym samym procesie (np. z serwera MCP,
#    ktory zyje dluzej niz jedno wywolanie CLI) nie chcemy robic tego za kazdym razem.
# 2) Crash CUDA/ctranslate2 na Windows (kod 0xC0000409 / 3221226505 bez znaku),
#    ktory potwierdzil sie NAWET z os._exit() na koncu main(). Powod: gdy
#    obiekt WhisperModel przestaje byc uzywany, Python natychmiast (synchronicznie,
#    W TRAKCIE dzialania skryptu, NIE dopiero przy zamykaniu interpretera)
#    niszczy go - to wlasnie natywne sprzatanie zasobow CUDA przez ctranslate2
#    w tym momencie potrafi wywolac crash. os._exit() na koncu main() nie ma tu
#    znaczenia, bo do crashu dochodzi dużo wczesniej. Trzymajac model w cache'u
#    (i nigdy go stamtad nie usuwajac), obiekt nigdy nie jest jawnie niszczony
#    w trakcie dzialania procesu - system operacyjny i tak zwolni cala
#    pamiec/VRAM gdy caly proces sie zakonczy (os._exit()).
_MODEL_CACHE = {}


def _load_model(model_size: str, device: str):
    """Zwraca zaladowany model z cache'u albo laduje go i zapamietuje na stale
    (patrz komentarz przy _MODEL_CACHE - to tez zapobiega crashowi CUDA)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise UserError(
            "Brak biblioteki faster-whisper.\n"
            "Zainstaluj: pip install faster-whisper"
        )

    key = (model_size, device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    compute_type = "float16" if device == "cuda" else "int8"
    print(f"[1/4] Ladowanie modelu Whisper '{model_size}' (device={device})...")
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        if device == "cuda":
            print(f"  GPU niedostepne ({e}), przelaczam na CPU...")
            try:
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
                key = (model_size, "cpu")
            except Exception as e2:
                raise UserError(f"Nie udalo sie zaladowac modelu Whisper (ani na GPU, ani na CPU): {e2}")
        else:
            raise UserError(f"Nie udalo sie zaladowac modelu Whisper: {e}")

    _MODEL_CACHE[key] = model
    return model


# ---------------------------------------------------------------------------
# 1. Transkrypcja audio -> lista slow z dokladnymi znacznikami czasu
# ---------------------------------------------------------------------------
def transcribe(audio_path: str, model_size: str, device: str, language,
                initial_prompt=None, vad_filter=False):
    model = _load_model(model_size, device)

    print("[1/4] Transkrypcja audio (moze chwile potrwac)...")
    try:
        segments, info = model.transcribe(
            audio_path,
            language=language,
            word_timestamps=True,
            # FIX: domyslnie WYLACZONE. Test na prawdziwej piosence (wokal +
            # gesty podklad muzyczny) pokazal, ze VAD (Silero, wbudowany w
            # faster-whisper) mylil fragmenty spiewu/rapu z basowym podkladem
            # za "cisze"/"nie-mowa" i CALKOWICIE je wycinal PRZED transkrypcja
            # - w tescie zostawal tylko 99 z ~435 realnie wykrywalnych slow
            # (77% strat). Dla nagran mowy bez muzyki mozna wlaczyc przez
            # --vad-filter, tam VAD dziala normalnie (wycina realna cisze).
            vad_filter=vad_filter,
            initial_prompt=initial_prompt,
        )
        words = []
        for seg in segments:
            for w in seg.words:
                text = w.word.strip()
                if text:
                    words.append({
                        "text": text,
                        "start": w.start,
                        "end": w.end,
                        "probability": float(getattr(w, "probability", 1.0) or 0.0),
                    })
    except Exception as e:
        raise UserError(f"Transkrypcja nie powiodla sie: {e}")

    if not words:
        hint = ""
        if language and str(language).lower() != "auto":
            hint = (
                f"\nWskazowka: wymuszony jezyk '{language}' moze nie zgadzac sie "
                f"z faktycznym jezykiem nagrania (np. audio jest po angielsku, a "
                f"jezyk ustawiony na 'pl') - sprobuj --language auto albo popraw kod jezyka."
            )
        raise UserError(f"Nie udalo sie wykryc zadnych slow w audio (sprawdz plik wejsciowy).{hint}")

    print(f"      Wykryty jezyk: {info.language} | slow: {len(words)}")
    return words


# ---------------------------------------------------------------------------
# 1b. Dopasowanie do tekstu piosenki (opcjonalne) - poprawia pisownie slow
#     rozpoznanych przez Whisper, ZACHOWUJAC oryginalne znaczniki czasu.
# ---------------------------------------------------------------------------
def _normalize_word(w: str) -> str:
    w = w.lower().strip()
    w = re.sub(r"[^\w]", "", w, flags=re.UNICODE)
    return w


def apply_lyrics_hint(words, lyrics_text: str):
    """Uzywa difflib.SequenceMatcher do znalezienia w tekscie piosenki
    fragmentow odpowiadajacych temu, co rozpoznal Whisper, i podmienia
    pisownie TYLKO tam, gdzie dopasowanie 1:1 jest jednoznaczne (rowna
    liczba slow po obu stronach w danym bloku). Znaczniki czasu (start/end)
    zawsze zostaja te, ktore wyznaczyl Whisper - to on wie kiedy slowo
    faktycznie padlo w wokalu, tekst piosenki tego nie mowi."""
    ref_words_raw = lyrics_text.split()
    if not ref_words_raw or not words:
        return words

    asr_norm = [_normalize_word(w["text"]) for w in words]
    ref_norm = [_normalize_word(w) for w in ref_words_raw]

    sm = difflib.SequenceMatcher(a=asr_norm, b=ref_norm, autojunk=False)
    corrected = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                if words[i1 + k]["text"] != ref_words_raw[j1 + k]:
                    words[i1 + k]["text"] = ref_words_raw[j1 + k]
                    corrected += 1
        # insert/delete i nierowne dlugosci blokow celowo pomijamy: proba
        # "wstrzykniecia" brakujacego slowa musialaby zgadywac jego czas
        # (interpolacja), co jest bardziej ryzykowne niz zostawienie tego,
        # co realnie rozpoznal Whisper.

    print(f"      Dopasowanie do tekstu piosenki: poprawiono pisownie {corrected}/{len(words)} slow")
    return words


def remove_structural_lyric_markers(words):
    """Usuwa z napisow znaczniki struktury utworu typu [chorus], [verse],
    [bridge], (hook), itp. - to metadane, nie tresc do wyswietlania."""
    if not words:
        return words

    marker_words = {
        "chorus", "hook", "verse", "bridge", "intro", "outro", "refrain",
        "refren", "zwrotka", "przedrefren", "postchorus", "prechorus",
    }

    cleaned = []
    removed = 0
    for w in words:
        text = str(w.get("text", "")).strip()
        if not text:
            continue

        # Typowe znaczniki sekcji: [chorus], [verse 1], (hook), {bridge}
        if re.fullmatch(r"[\[{(]\s*[^\]})]{1,40}\s*[\]})]", text):
            removed += 1
            continue

        # W praktyce po dopasowaniu pisowni zdarzaja sie tez warianty typu
        # [chorus]: albo sam token z numerem. Rozpoznajemy je ostroznie.
        simple = re.sub(r"[^A-Za-z0-9]", "", text).lower()
        if simple:
            for marker in marker_words:
                if simple == marker or re.fullmatch(rf"{marker}[0-9]+", simple):
                    removed += 1
                    text = ""
                    break
        if not text:
            continue

        w["text"] = text
        cleaned.append(w)

    if removed:
        print(f"      Usunieto znaczniki sekcji z napisow: {removed}")

    return cleaned


def probe_audio_duration(audio_path: str) -> float:
    dur = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", audio_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        return float(dur.stdout.strip())
    except ValueError:
        raise UserError(f"Nie udalo sie odczytac dlugosci audio przez ffprobe: {dur.stderr[-500:]}")


def extract_lyrics_from_metadata(audio_path: str) -> str | None:
    """Probuje wyciagnac tekst piosenki z tagow metadanych audio (np. Suno).
    Zwraca None, jesli brak sensownego tekstu."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-show_entries", "format_tags",
            "-of", "json",
            audio_path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return None

    try:
        data = json.loads(probe.stdout)
    except Exception:
        return None

    tags = ((data or {}).get("format") or {}).get("tags") or {}
    if not isinstance(tags, dict) or not tags:
        return None

    preferred = [
        "lyrics-eng", "lyrics", "unsyncedlyrics", "syncedlyrics", "lyric",
    ]

    normalized = {str(k).strip().lower(): v for k, v in tags.items()}
    candidates = []

    for k in preferred:
        v = normalized.get(k)
        if isinstance(v, str) and v.strip():
            candidates.append(v)

    # Fallback: dowolny tag zawierajacy "lyric"
    if not candidates:
        for k, v in normalized.items():
            if "lyric" in k and isinstance(v, str) and v.strip():
                candidates.append(v)

    if not candidates:
        return None

    # Bierzemy najdluzszy sensowny kandydat i lekko czyscimy whitespace.
    text_raw = max(candidates, key=lambda s: len(s))
    text_raw = text_raw.replace("\u200b", " ")
    text_raw = re.sub(r"\r\n?", "\n", text_raw)
    text_raw = re.sub(r"\n{3,}", "\n\n", text_raw)
    text_raw = re.sub(r"[ \t]{2,}", " ", text_raw)
    cleaned = text_raw.strip()

    # Bezpieczenstwo: odrzuc bardzo krotkie / bezuzyteczne metadane.
    if len(cleaned) < 30:
        return None

    return cleaned


def normalize_word_timings(words, sync_offset_ms: int = 0, audio_duration: float | None = None,
                           low_conf_threshold: float = 0.35, low_conf_push_ms: int = 90):
    """Globalnie przesuwa timestampy i lekko opoznia start slow o niskiej pewnosci.
    To ogranicza efekt "wyskakuje za wczesnie" przy spiewie/rapie z podkladem."""
    if not words:
        return words

    offset_s = sync_offset_ms / 1000.0
    pushed = 0
    low_conf_examples = []

    for w in words:
        start = w["start"] + offset_s
        end = w["end"] + offset_s

        if start < 0:
            start = 0.0
        if end <= start:
            end = start + 0.03

        prob = float(w.get("probability", 1.0) or 0.0)
        if prob < low_conf_threshold:
            max_push = max(0.0, min((end - start) * 0.45, low_conf_push_ms / 1000.0))
            pushed_start = min(end - 0.02, start + max_push)
            if pushed_start > start:
                start = pushed_start
                pushed += 1
                if len(low_conf_examples) < 6:
                    low_conf_examples.append((w["text"], prob))

        if audio_duration is not None:
            max_t = max(0.0, audio_duration)
            start = min(start, max_t)
            end = min(end, max_t)
            if end <= start:
                end = min(max_t, start + 0.03)

        w["start"] = start
        w["end"] = end

    if sync_offset_ms:
        print(f"      Zastosowano globalny --sync-offset: {sync_offset_ms} ms")

    if pushed:
        examples_txt = ", ".join([f"{t}({p:.2f})" for (t, p) in low_conf_examples])
        print(
            "      [UWAGA] Timing skorygowany dla slow o niskiej pewnosci "
            f"({pushed}/{len(words)}). Przykladowe slowa: {examples_txt}"
        )

    return words


def sanitize_ass_color(value: str | None, fallback: str) -> str:
    """Akceptuje tylko format ASS &H00BBGGRR, inaczej zwraca fallback."""
    if value is None:
        return fallback
    v = str(value).strip().upper()
    if re.fullmatch(r"&H[0-9A-F]{8}", v):
        return v
    return fallback


def build_timing_report(words, low_conf_threshold: float = 0.35):
    """Buduje raport timingu do ewentualnej recznej korekty w trudnych przypadkach.
    Domyslnie sluzy glownie do flagowania podejrzanych slow (niskie confidence,
    nienaturalna dlugosc)."""
    report_words = []
    flagged = 0
    for i, w in enumerate(words):
        start = float(w.get("start", 0.0) or 0.0)
        end = float(w.get("end", start + 0.03) or (start + 0.03))
        if end <= start:
            end = start + 0.03
        duration = end - start
        prob = float(w.get("probability", 1.0) or 0.0)

        flags = []
        if prob < low_conf_threshold:
            flags.append("low_confidence")
        if duration < 0.03:
            flags.append("too_short")
        elif duration > 1.5:
            flags.append("too_long")

        if flags:
            flagged += 1

        report_words.append({
            "index": i,
            "text": str(w.get("text", "")),
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(duration, 3),
            "probability": round(prob, 4),
            "flags": flags,
        })

    return {
        "version": 1,
        "summary": {
            "word_count": len(report_words),
            "flagged_count": flagged,
            "low_conf_threshold": low_conf_threshold,
        },
        "words": report_words,
    }


def _apply_timing_overrides(report_data):
    """Wczytuje slowa z JSON korekt i zwraca liste slow w formacie wewnetrznym.
    Oczekiwany format: {"words": [{"text", "start", "end", "probability"?}, ...]}"""
    if not isinstance(report_data, dict):
        raise UserError("Niepoprawny plik korekt: oczekiwany obiekt JSON.")

    entries = report_data.get("words")
    if not isinstance(entries, list) or not entries:
        raise UserError("Niepoprawny plik korekt: pole 'words' musi byc niepusta lista.")

    out = []
    prev_start = 0.0
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            continue

        txt = str(e.get("text", "")).strip()
        if not txt:
            continue

        try:
            start = float(e.get("start"))
            end = float(e.get("end"))
        except Exception:
            raise UserError(f"Niepoprawne czasy w korekcie (index={i}).")

        start = max(0.0, start)
        if i > 0:
            start = max(start, prev_start)
        if end <= start:
            end = start + 0.03

        prob_raw = e.get("probability", 1.0)
        try:
            prob = float(prob_raw)
        except Exception:
            prob = 1.0

        out.append({
            "text": txt,
            "start": start,
            "end": end,
            "probability": max(0.0, min(1.0, prob)),
        })
        prev_start = start

    if not out:
        raise UserError("Plik korekt nie zawiera zadnych poprawnych slow.")

    print(f"      Wczytano reczne korekty timingu: {len(out)} slow")
    return out


def save_timing_report(words, output_path: str | None, metadata: dict | None = None,
                       low_conf_threshold: float = 0.35):
    if not output_path:
        return None

    payload = build_timing_report(words, low_conf_threshold=low_conf_threshold)
    if metadata and isinstance(metadata, dict):
        payload["meta"] = metadata

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"      Zapisano raport timingu do korekt: {out_path}")
    return str(out_path)


# ---------------------------------------------------------------------------
# 2. Grupowanie slow w krotkie "linijki" + budowa pliku .ass z animacja
# ---------------------------------------------------------------------------
def group_words(words, max_words=4, pause_gap=0.7):
    """Dzieli slowa na krotkie chunki (linijki) po max_words slow,
    albo wczesniej, jesli miedzy slowami jest wyrazna pauza (pause_gap sek)."""
    chunks, current = [], []
    for w in words:
        if current:
            gap = w["start"] - current[-1]["end"]
            if gap > pause_gap or len(current) >= max_words:
                chunks.append(current)
                current = []
        current.append(w)
    if current:
        chunks.append(current)
    return chunks


def group_line_blocks(chunks, lines_per_block=2, block_gap=0.9):
    """Laczy linijki (chunks) w bloki widoczne jednoczesnie na ekranie.
    Blok konczy sie po osiagnieciu limitu linijek lub wyraznej przerwie."""
    blocks = []
    current = []

    for chunk in chunks:
        if not chunk:
            continue
        if current:
            prev = current[-1]
            gap = chunk[0]["start"] - prev[-1]["end"]
            if len(current) >= lines_per_block or gap > block_gap:
                blocks.append(current)
                current = []
        current.append(chunk)

    if current:
        blocks.append(current)

    return blocks


def ass_time(t: float) -> str:
    """Sekundy -> format czasu ASS: H:MM:SS.cc"""
    if t < 0:
        t = 0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def _fit_fontsize(base_fontsize: int, word_count: int) -> int:
    """Lekko zmniejsza fontsize dla dluzszych linijek (>4 slow), zeby
    ograniczyc ryzyko zawijania sie tekstu / wyjezdzania poza kadr przy
    duzym --max-words (zwlaszcza w polaczeniu z --tilt)."""
    if word_count <= 4:
        return base_fontsize
    shrink = 1.0 - min(0.35, 0.05 * (word_count - 4))
    return max(int(base_fontsize * shrink), int(base_fontsize * 0.65))


def _anchor_xy(width, height, alignment, margin_v):
    """Punkt zakotwiczenia (x,y) dla \\pos/\\move, zgodny z tym gdzie i tak
    ladowalby tekst bez \\pos przy danym alignment+margin_v (2=dol-srodek,
    5=srodek ekranu). Uzywamy go jawnie, bo losowe warianty 'wjazdu' ponizej
    potrzebuja jakiegos punktu docelowego do animowania pozycji w stron ktora."""
    x = width // 2
    y = height // 2 if alignment == 5 else height - margin_v
    return x, y


def _pick_line_style(rng: "random.Random", tilt_max: float, width: int, height: int,
                     random_tilt_lines: bool = True):
    """Losuje wyglad POJEDYNCZEJ linijki: kierunek 'wjazdu' na ekran, kat
    przechylenia i skale fontsize - zeby kolejne linijki nie wygladaly tak
    samo (tak jak w referencyjnym stylu: raz prosto, raz przechylone, raz
    wjezdza z gory, raz z lewej, raz po prostu wskakuje na srodku, raz
    wieksza czcionka raz mniejsza).

    Zwraca (entrance, x_offset, y_offset, tilt_deg, fontsize_scale).
    entrance: "pop" (bez wjazdu, stala pozycja) / "top" / "left".
    x_offset/y_offset: przesuniecie startowe wzgledem docelowej pozycji,
    uzywane tylko dla "top"/"left" (przy "pop" oba sa 0)."""
    entrance = rng.choice(["pop", "pop", "top", "left"])
    if entrance == "top":
        x_offset, y_offset = 0, -int(height * 0.18)
    elif entrance == "left":
        x_offset, y_offset = -int(width * 0.22), 0
    else:
        x_offset, y_offset = 0, 0

    # tilt_max to teraz MAKSYMALNY kat uzywany losowo dla CZESCI linijek -
    # nie jest juz doklejany do kazdej linijki z osobna (to byla przyczyna
    # zgloszonego problemu: "tekst jest przechylony zawsze"). tilt_max=0
    # (domyslne) dalej oznacza brak przechylenia w ogole - zachowuje to
    # wczesniej przetestowane zachowanie "--tilt 0 -> zero tagow \\frz".
    if tilt_max and random_tilt_lines:
        tilt_deg = round(rng.uniform(-abs(tilt_max), abs(tilt_max)), 1)
    else:
        tilt_deg = round(tilt_max, 1) if tilt_max else 0

    fontsize_scale = rng.uniform(0.82, 1.25)
    return entrance, x_offset, y_offset, tilt_deg, fontsize_scale


def _line_base_position(width, height, alignment, margin_v, fontsize, block_idx, line_idx):
    # Uzywamy jawnego \an7+\pos (top-left), zeby doklejanie slow w prawo
    # bylo przewidywalne i stabilne wizualnie.
    if alignment == 7:
        # Tryb referencyjny "male.mp4": duzy tekst z gory po skosie.
        base_x = int(width * 0.06)
        base_y = int(height * 0.15)
        block_x_jitter = int((block_idx % 2) * max(8, fontsize * 0.05))
        block_y_jitter = int((block_idx % 2) * max(6, fontsize * 0.04))

        line_step_y = max(int(fontsize * 0.94), fontsize - 4)
        line_step_x = max(int(fontsize * 0.10), 8)
    elif alignment == 5:
        base_x = int(width * 0.28)
        base_y = int(height * 0.40)
        block_x_jitter = int((block_idx % 3) * max(10, fontsize * 0.10))
        block_y_jitter = int((block_idx % 2) * max(8, fontsize * 0.07))

        # Wiekszy pionowy odstep i mniejszy poziomy "schodek" zmniejszaja
        # ryzyko przecinania sie dwoch dlugich linijek.
        line_step_y = max(int(fontsize * 1.36), fontsize + 22)
        line_step_x = max(int(fontsize * 0.18), 10)
    else:
        base_x = int(width * 0.18)
        base_y = max(36, height - margin_v - int(fontsize * 2.8))
        block_x_jitter = int((block_idx % 3) * max(10, fontsize * 0.10))
        block_y_jitter = int((block_idx % 2) * max(8, fontsize * 0.07))
        line_step_y = max(int(fontsize * 1.36), fontsize + 22)
        line_step_x = max(int(fontsize * 0.18), 10)

    x = base_x + block_x_jitter + line_idx * line_step_x
    y = base_y + block_y_jitter + line_idx * line_step_y
    return x, y


def _build_block_tilt_schedule(block_start_s, block_ready_s, block_end_s, wobble_enabled,
                               amplitude, speed_ms, base_frx, base_fry):
    """Buduje harmonogram wspolnego odchylenia 3D (frx/fry) dla calego bloku.
    Czasy sa zwracane wzgledem startu bloku (ms), zeby kazda linijka mogla
    dostac ten sam ruch zsynchronizowany absolutnie w czasie."""
    if not wobble_enabled:
        return []
    if amplitude <= 0:
        return []
    if speed_ms <= 0:
        return []

    start_ms = max(0, int((block_ready_s - block_start_s) * 1000))
    end_ms = max(start_ms + 1, int((block_end_s - block_start_s) * 1000))
    if end_ms - start_ms < max(220, speed_ms // 2):
        return []

    half = max(120, int(speed_ms // 2))
    phase = 1
    t0 = start_ms
    schedule = []

    while t0 < end_ms:
        t1 = min(end_ms, t0 + half)
        # "Do tylu i na bok": frx i fry zmieniaja sie wspolbiegnie w przeciwnych kierunkach.
        target_frx = round(base_frx + (-amplitude if phase > 0 else amplitude), 2)
        target_fry = round(base_fry + (amplitude if phase > 0 else -amplitude), 2)
        schedule.append((t0, t1, target_frx, target_fry))
        t0 = t1
        phase *= -1

    back_start = max(start_ms, end_ms - max(180, half))
    schedule.append((back_start, end_ms, round(base_frx, 2), round(base_fry, 2)))
    return schedule


def build_ass(chunks, width, height, fontname, fontsize, color, outline_color,
              alignment, margin_v, pop_ms, hold_tail, tilt=0, matte=False, seed=0,
              dynamic_mode="random", tilt_x=0.0, tilt_y=0.0,
              random_tilt_lines=True, glow=False, glow_color="&H0000D7FF", glow_strength=12,
              lines_per_block=2, block_gap=0.9, wobble=True, wobble_amplitude=3.0, wobble_speed=600):
    """Buduje plik napisow .ass. Kazde slowo w linii ma wlasny efekt
    'pop-in' (skala + zanik), odpalany dokladnie w momencie, gdy pada w wokalu.
    Dodatkowo kazda LINIJKA losowo dostaje jeden z kilku wariantow wygladu
    (patrz _pick_line_style) - tak zeby calosc nie wygladala monotonnie.

    seed: ta sama wartosc MUSI byc przekazana do obu wywolan build_ass()
    (matte=False i matte=True) dla tych samych chunks - inaczej losowanie
    "rozjedzie sie" miedzy warstwa kolorow a warstwa maski alfa i tekst nie
    bedzie sie pokrywal z wlasnym cieniem/alfa po zlozeniu (alphamerge).

    matte=True: wymusza pelny bialy fill + bialy outline (ignorujac
    parametry color/outline) - uzywane do wygenerowania maski alfa w
    render_video(), nie do wyswietlania."""
    rng = random.Random(seed)

    if matte:
        color = "&H00FFFFFF"
        outline_color = "&H00FFFFFF"
        glow_color = "&H00FFFFFF"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,{fontname},{fontsize},{color},&H000000FF,{outline_color},&H00000000,-1,0,0,0,100,100,0,0,1,6,0,{alignment},80,80,{margin_v},1
Style: Glow,{fontname},{fontsize},{glow_color},&H000000FF,{glow_color},&H00000000,-1,0,0,0,100,100,0,0,1,2,0,{alignment},80,80,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = []
    blocks = group_line_blocks(
        chunks,
        lines_per_block=max(1, int(lines_per_block)),
        block_gap=max(0.05, float(block_gap)),
    )
    for block_idx, block in enumerate(blocks):
        block_start = block[0][0]["start"]
        block_last_word_end = max(line[-1]["end"] for line in block)
        block_end = block_last_word_end + hold_tail
        next_start = None

        if block_idx + 1 < len(blocks):
            next_start = blocks[block_idx + 1][0][0]["start"]
            block_end = min(block_end, next_start - 0.02)

        # Dla wspolnego odchylenia 3D po skompletowaniu dwoch linijek potrzebujemy
        # chwili, zeby efekt byl faktycznie widoczny. Wydluzamy ogon bloku tylko
        # tam, gdzie nie koliduje to ze startem kolejnego bloku.
        if wobble and len(block) >= 2:
            min_tail_for_tilt = min(1.0, max(0.45, float(wobble_speed) / 1000.0))
            desired_end = block_last_word_end + min_tail_for_tilt
            if next_start is not None:
                desired_end = min(desired_end, next_start - 0.02)
            block_end = max(block_end, desired_end)

        block_end = max(block_end, block_start + 0.05)

        # Wspolny trigger odchylenia 3D dopiero po skompletowaniu calego bloku
        # (np. 2 linijki), zeby obie linijki przechylaly sie jednoczesnie.
        block_ready = max(line[-1]["end"] for line in block)
        block_tilt_schedule = _build_block_tilt_schedule(
            block_start_s=block_start,
            block_ready_s=block_ready,
            block_end_s=block_end,
            wobble_enabled=bool(wobble) and len(block) >= 2,
            amplitude=float(wobble_amplitude),
            speed_ms=int(wobble_speed),
            base_frx=float(tilt_x),
            base_fry=float(tilt_y),
        )

        # Jeden wspolny kat 2D dla calego bloku, aby obie linijki byly rownolegle
        # (eliminacja efektu nachodzenia przy przeciwnych katach).
        if dynamic_mode == "static":
            block_tilt_deg = round(float(tilt or 0), 2)
        else:
            if tilt:
                if random_tilt_lines:
                    block_tilt_deg = round(rng.uniform(-abs(tilt), abs(tilt)), 2)
                else:
                    block_tilt_deg = round(float(tilt), 2)
            else:
                block_tilt_deg = 0.0

        for line_idx, line_words in enumerate(block):
            line_start = line_words[0]["start"]
            line_end = max(line_start + 0.05, block_end)

            if dynamic_mode == "static":
                fs_scale = 1.0
            else:
                fs_scale = rng.uniform(0.90, 1.12)

            # Delikatny "schodek": kolejne linijki nizej i odrobine bardziej w prawo.
            pos_x, pos_y = _line_base_position(
                width, height, alignment, margin_v, fontsize, block_idx, line_idx
            )

            eff_fontsize = _fit_fontsize(int(fontsize * fs_scale), len(line_words))
            base_tags = [f"\\an7\\pos({pos_x},{pos_y})"]
            base_tags.append(f"\\frz{block_tilt_deg}")
            if tilt_x:
                base_tags.append(f"\\frx{round(tilt_x, 2)}")
            if tilt_y:
                base_tags.append(f"\\fry{round(tilt_y, 2)}")
            if eff_fontsize != fontsize:
                base_tags.append(f"\\fs{eff_fontsize}")

            if block_tilt_schedule:
                rel_shift = int((line_start - block_start) * 1000)
                wobble_tags = []
                for abs_s, abs_e, target_frx, target_fry in block_tilt_schedule:
                    rel_s = max(0, abs_s - rel_shift)
                    rel_e = max(rel_s + 1, abs_e - rel_shift)
                    wobble_tags.append(f"\\t({rel_s},{rel_e},\\frx{target_frx}\\fry{target_fry})")
                base_tags.append("".join(wobble_tags))

            parts = ["{" + "".join(base_tags) + "}"]
            for w in line_words:
                rel_start_ms = max(0, int((w["start"] - line_start) * 1000))
                rel_pop_end_ms = rel_start_ms + max(1, pop_ms)
                tag = (
                    f"{{\\alpha&HFF&\\fscx55\\fscy55"
                    f"\\t({rel_start_ms},{rel_pop_end_ms},\\alpha&H00&\\fscx100\\fscy100)}}"
                )
                parts.append(tag + w["text"])

            text = " ".join(parts)

            if glow and glow_strength > 0:
                glow_text = f"{{\\blur{int(glow_strength)}}}" + text
                lines.append(
                    f"Dialogue: 0,{ass_time(line_start)},{ass_time(line_end)},Glow,,0,0,0,,{glow_text}"
                )

            lines.append(
                f"Dialogue: 1,{ass_time(line_start)},{ass_time(line_end)},Word,,0,0,0,,{text}"
            )

    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. Render ffmpegiem: dwuprzebiegowa maska luminancji -> czysta alfa
#    (bez kolorowych prazkow, ktore daje zwykly green-screen colorkey)
# ---------------------------------------------------------------------------
def render_video(display_content, matte_content, audio_path, output_path,
                  width, height, fps, keep_audio, keep_ass):
    if shutil.which("ffmpeg") is None:
        raise UserError(
            "Nie znaleziono ffmpeg w PATH.\n"
            "Pobierz: https://www.gyan.dev/ffmpeg/builds/ (paczka 'full')\n"
            "i dodaj folder bin do zmiennej PATH w Windows."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # FIX: poprzednio byly tu dwie identyczne galezie (if keep_audio / else)
    # liczace to samo ffprobe - martwy kod. Dlugosc audio jest potrzebna
    # zawsze (zeby oba przebiegi mialy identyczna liczbe klatek), niezaleznie
    # od tego czy sciezka audio trafi do finalnego pliku.
    #
    # FIX (encoding="utf-8", errors="replace" na WSZYSTKICH subprocess.run
    # ponizej): bez tego Python dekoduje stdout/stderr ffmpeg/ffprobe kodowaniem
    # domyslnym dla systemu (na polskim Windows to cp1250), a nie UTF-8. ffmpeg
    # potrafi wypisac znaki spoza cp1250 (np. w banerze wersji albo w nazwach
    # plikow), co rzucalo UnicodeDecodeError w watku subprocess._readerthread -
    # widoczne u Ciebie w logu, choc akurat tym razem render i tak sie udal.
    # Przy realnym bledzie ffmpeg ten sam crash moglby jednak ukryc prawdziwy
    # komunikat bledu zamiast go pokazac.
    dur = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", audio_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        seconds = float(dur.stdout.strip())
    except ValueError:
        raise UserError(f"Nie udalo sie odczytac dlugosci audio przez ffprobe: {dur.stderr[-500:]}")

    # FIX: pliki .ass sa teraz zawsze renderowane z bezpiecznego katalogu
    # tymczasowego o prostej, stalej nazwie. Poprzednio sciezka .ass byla
    # budowana z --output i tylko czesciowo escapowana (_ff_path escapowal
    # \ i :, ale NIE apostrof) - jesli finalna sciezka zawierala apostrof
    # (np. "C:\Users\Jan's Music\..."), filtr ass= w ffmpeg gubil sie przy
    # parsowaniu i render konczyl sie 0-bajtowym plikiem / bledem
    # "Unable to parse option value... as image size".
    tmp_dir = Path(tempfile.mkdtemp(prefix="lyricvid_"))
    display_ass_tmp = tmp_dir / "display.ass"
    matte_ass_tmp = tmp_dir / "matte.ass"
    display_video = tmp_dir / "_pass_display.mp4"
    matte_video = tmp_dir / "_pass_matte.mp4"

    display_ass_tmp.write_text(display_content, encoding="utf-8")
    matte_ass_tmp.write_text(matte_content, encoding="utf-8")

    def _ff_path(p: Path) -> str:
        return str(p.resolve()).replace("\\", "/").replace(":", "\\:")

    def render_pass(ass_path: Path, out_path: Path):
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r={fps}",
            "-t", str(seconds),
            "-vf", f"ass='{_ff_path(ass_path)}'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            print(result.stderr[-3000:])
            raise UserError(f"Render nie powiodl sie ({out_path.name}) - patrz log ffmpeg powyzej.")

    try:
        print("[3/4] Renderowanie warstwy tekstu...")
        render_pass(display_ass_tmp, display_video)
        print("[4/4] Renderowanie maski przezroczystosci i laczenie...")
        render_pass(matte_ass_tmp, matte_video)

        merge_cmd = ["ffmpeg", "-y", "-i", str(display_video), "-i", str(matte_video)]
        if keep_audio:
            merge_cmd += ["-i", audio_path]

        filter_complex = "[1:v]format=gray[a];[0:v][a]alphamerge,format=yuva444p10le[outv]"
        merge_cmd += ["-filter_complex", filter_complex, "-map", "[outv]"]
        if keep_audio:
            merge_cmd += ["-map", "2:a", "-c:a", "pcm_s16le", "-shortest"]
        merge_cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", str(output_path)]

        result = subprocess.run(merge_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            print(result.stderr[-3000:])
            raise UserError("Laczenie warstw nie powiodlo sie - patrz log ffmpeg powyzej.")

        if keep_ass:
            final_display = str(output_path.with_suffix("")) + "_display.ass"
            final_matte = str(output_path.with_suffix("")) + "_matte.ass"
            shutil.copy(display_ass_tmp, final_display)
            shutil.copy(matte_ass_tmp, final_matte)
            print(f"      Zachowano: {final_display}, {final_matte}")

    finally:
        # FIX: poprzednio nie bylo try/finally w ogole - jesli render_pass
        # albo laczenie wywalilo sie w polowie (albo user przerwal Ctrl+C),
        # _pass_display.mp4 / _pass_matte.mp4 zostawaly osierocone w folderze
        # docelowym na zawsze. Blok finally sprzata je przy kazdym wyjsciu z
        # tej funkcji - sukcesie, bledzie ffmpeg i KeyboardInterrupt.
        # (Nie da sie tym zagwarantowac sprzatania po twardym SIGKILL/awarii
        # zasilania - to fundamentalne ograniczenie kazdego podejscia
        # opartego o pliki tymczasowe, nie tylko tego skryptu.)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"Gotowe -> {output_path}")


# ---------------------------------------------------------------------------
def _build_arg_parser():
    p = argparse.ArgumentParser(description="Generator dynamicznych napisow (lyric video) z przezroczystym tlem.")
    p.add_argument("--audio", required=True, help="Plik audio z wokalem (mp3/wav/...)")
    p.add_argument("--output", default="napisy.mov", help="Plik wyjsciowy .mov (domyslnie napisy.mov)")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--model", default="small", help="Model whisper: tiny/base/small/medium/large-v3")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--language", default="pl", help="Kod jezyka (pl, en...) lub 'auto'")
    p.add_argument("--font", default="Anton", help="Nazwa fontu zainstalowanego w systemie (np. Anton, Impact, Bebas Neue)")
    p.add_argument("--fontsize", type=int, default=100)
    p.add_argument("--color", default="&H00FFFFFF", help="Kolor tekstu ASS (BGR), domyslnie bialy")
    p.add_argument("--outline", default="&H00000000", help="Kolor obrysu ASS (BGR), domyslnie czarny")
    p.add_argument("--alignment", type=int, default=7, help="Pozycja referencyjna: 7=gora-lewa, 5=srodek, 2=dol-srodek")
    p.add_argument("--margin-v", type=int, default=140, help="Margines pionowy od dolu/gory (px)")
    p.add_argument("--max-words", type=int, default=4, help="Ile slow max w jednej linijce")
    p.add_argument("--lines-per-block", type=int, default=2, help="Maksymalna liczba linijek widocznych jednoczesnie w jednym bloku")
    p.add_argument("--block-gap", type=float, default=0.9, help="Przerwa (sekundy) po ktorej zaczyna sie nowy blok")
    p.add_argument("--pop-ms", type=int, default=150, help="Czas trwania animacji pop-in (ms)")
    p.add_argument("--sync-offset", type=int, default=0, help="Globalne przesuniecie synchronizacji slow (ms, moze byc ujemne)")
    p.add_argument("--tilt", type=float, default=0, help="MAKSYMALNY kat przechylenia w stopniach (np. 8) - uzywany losowo tylko dla CZESCI linijek, reszta zostaje prosta albo dostaje inny wjazd (z gory/z lewej/na srodku). 0 = brak przechylenia w ogole.")
    p.add_argument("--tilt-x", type=float, default=0, help="Obrot 3D wokol osi X (np. -12 = odchylenie do tylu).")
    p.add_argument("--tilt-y", type=float, default=0, help="Obrot 3D wokol osi Y (np. 10 = obrot boczny).")
    p.add_argument("--dynamic-mode", default="random", choices=["random", "static"], help="Tryb animacji linijek: random (losowe warianty wejscia/tiltu/rozmiaru) albo static (staly wyglad).")
    p.add_argument("--no-random-tilt-lines", action="store_false", dest="random_tilt_lines", help="Wylacz losowy kat nachylenia dla kazdej linijki (uzyj stalego --tilt).")
    p.set_defaults(random_tilt_lines=True)
    p.add_argument("--seed", type=int, default=None, help="Ziarno losowosci dla wariantow linijek (wjazd/tilt/fontsize) - podaj to samo, zeby powtorzyc identyczny wyglad. Domyslnie losowe za kazdym razem.")
    p.add_argument("--lyrics-file", default=None, help="Plik .txt z tekstem piosenki - pomaga Whisperowi (initial_prompt) i koryguje pisownie rozpoznanych slow")
    p.add_argument("--lyrics-text", default=None, help="Tekst piosenki podany bezposrednio jako string (alternatywa dla --lyrics-file, wygodne np. z GUI)")
    p.add_argument("--timings-json-in", default=None, help="Opcjonalny plik JSON z recznymi korektami slow/czasow (pomija transkrypcje)")
    p.add_argument("--timings-json-out", default=None, help="Gdzie zapisac raport timingu JSON do ewentualnej recznej korekty")
    p.add_argument("--no-caps", action="store_false", dest="caps", help="Wylacz wymuszanie WIELKICH LITER w napisach")
    p.set_defaults(caps=True)
    p.add_argument("--glow", action="store_true", help="Wlacz poswiate (glow) pod tekstem")
    p.add_argument("--glow-color", default="&H0000D7FF", help="Kolor glow ASS (BGR), domyslnie zolty")
    p.add_argument("--glow-strength", type=int, default=12, help="Sila rozmycia glow (np. 12)")
    p.add_argument("--wobble", action="store_true", help="Wlacz subtelne kolysanie linijki po jej skompletowaniu")
    p.add_argument("--no-wobble", action="store_false", dest="wobble", help="Wylacz kolysanie linijki")
    p.set_defaults(wobble=True)
    p.add_argument("--wobble-amplitude", type=float, default=3.0, help="Amplituda kolysania (stopnie)")
    p.add_argument("--wobble-speed", type=int, default=600, help="Predkosc kolysania: ms na cykl")
    p.add_argument("--no-audio", action="store_true", help="Nie dolaczaj sciezki audio do wyniku (samo wideo)")
    p.add_argument("--keep-ass", action="store_true", help="Zachowaj wygenerowane pliki .ass do podejrzenia/edycji")
    p.add_argument("--vad-filter", action="store_true", help="Wlacz filtr ciszy (VAD) przed transkrypcja - dobre dla czystej mowy bez muzyki, ALE potrafi wycinac spiew/rap z mocnym podkladem muzycznym (domyslnie wylaczone)")
    return p


def _run(args):
    audio_path = str(Path(args.audio).resolve())
    if not Path(audio_path).exists():
        raise UserError(f"Nie znaleziono pliku audio: {audio_path}")

    language = None if args.language.lower() == "auto" else args.language

    manual_lyrics_text = None
    if args.lyrics_file:
        lp = Path(args.lyrics_file)
        if not lp.exists():
            raise UserError(f"Nie znaleziono pliku z tekstem piosenki: {lp}")
        manual_lyrics_text = lp.read_text(encoding="utf-8", errors="ignore").strip()
    elif args.lyrics_text:
        manual_lyrics_text = args.lyrics_text.strip()

    meta_lyrics = extract_lyrics_from_metadata(audio_path)
    if meta_lyrics:
        lyrics_text = meta_lyrics
        print("      Wykryto tekst piosenki w metadanych audio - uzywam go jako podpowiedzi i korekty.")
    else:
        lyrics_text = manual_lyrics_text

    initial_prompt = None
    if lyrics_text:
        # Whisper initial_prompt ma praktyczny limit ok. 224 tokenow - bierzemy
        # poczatek tekstu jako "podpowiedz" stylu/slownictwa/pisowni, nie caly
        # utwor (i tak nie pomoglby caly, bo model uwzglednia tylko ogon promptu).
        initial_prompt = " ".join(lyrics_text.split())[:800]

    if args.tilt and abs(args.tilt) >= 20 and args.max_words > 6:
        print(
            f"      [UWAGA] Duzy kat (--tilt {args.tilt}) razem z dlugimi liniami "
            f"(--max-words {args.max_words}) moze powodowac wyjezdzanie tekstu poza "
            f"kadr po przechyleniu. Przy takich katach zalecane --max-words <= 5."
        )

    safe_glow_color = sanitize_ass_color(args.glow_color, "&H0000D7FF")
    if str(args.glow_color).strip().upper() != safe_glow_color:
        print(f"      [UWAGA] Niepoprawny --glow-color '{args.glow_color}', uzywam domyslnego {safe_glow_color}")

    timings_json_out = args.timings_json_out
    if not timings_json_out:
        timings_json_out = str(Path(args.output).with_suffix("")) + "_timings.json"

    if args.timings_json_in:
        in_path = Path(args.timings_json_in)
        if not in_path.exists():
            raise UserError(f"Nie znaleziono pliku korekt timingu: {in_path}")
        try:
            timing_data = json.loads(in_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception as e:
            raise UserError(f"Nie udalo sie odczytac pliku korekt timingu: {e}")
        words = _apply_timing_overrides(timing_data)
    else:
        words = transcribe(audio_path, args.model, args.device, language,
                           initial_prompt=initial_prompt, vad_filter=args.vad_filter)

    audio_duration = probe_audio_duration(audio_path)
    words = normalize_word_timings(words, sync_offset_ms=args.sync_offset, audio_duration=audio_duration)

    if lyrics_text and not args.timings_json_in:
        print("[2/4] Dopasowywanie transkrypcji do podanego tekstu piosenki...")
        words = apply_lyrics_hint(words, lyrics_text)

    words = remove_structural_lyric_markers(words)
    if not words:
        raise UserError("Po odfiltrowaniu znacznikow sekcji (np. [chorus]) nie zostaly zadne slowa do wyswietlenia.")

    save_timing_report(
        words,
        timings_json_out,
        metadata={
            "audio": audio_path,
            "language": args.language,
            "model": args.model,
            "generated_at": int(os.path.getmtime(audio_path)) if Path(audio_path).exists() else None,
        },
    )

    if args.caps:
        for w in words:
            w["text"] = w["text"].upper()

    print("[2/4] Budowanie animowanych napisow (.ass)...")
    chunks = group_words(words, max_words=args.max_words)

    # WAZNE: seed generowany RAZ i wspoldzielony przez oba wywolania build_ass()
    # (warstwa "display" i warstwa "matte") - inaczej losowe warianty linijek
    # (wjazd/tilt/fontsize) rozjadaby sie miedzy warstwami i po alphamerge
    # tekst nie pokrywalby sie z wlasna maska przezroczystosci.
    seed = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)
    if args.keep_ass:
        print(f"      Seed wariantow linijek: {seed} (uzyj --seed {seed} zeby powtorzyc ten sam wyglad)")

    common = dict(
        chunks=chunks, width=args.width, height=args.height,
        fontname=args.font, fontsize=args.fontsize,
        alignment=args.alignment, margin_v=args.margin_v,
        pop_ms=args.pop_ms, hold_tail=0.25, tilt=args.tilt, seed=seed,
        dynamic_mode=args.dynamic_mode, tilt_x=args.tilt_x, tilt_y=args.tilt_y,
        random_tilt_lines=args.random_tilt_lines,
        glow=args.glow, glow_color=safe_glow_color, glow_strength=max(0, int(args.glow_strength)),
        lines_per_block=max(1, int(args.lines_per_block)),
        block_gap=max(0.05, float(args.block_gap)),
        wobble=bool(args.wobble), wobble_amplitude=max(0.0, float(args.wobble_amplitude)),
        wobble_speed=max(120, int(args.wobble_speed)),
    )
    display_content = build_ass(color=args.color, outline_color=args.outline, matte=False, **common)
    matte_content = build_ass(color=args.color, outline_color=args.outline, matte=True, **common)

    render_video(
        display_content, matte_content, audio_path, args.output,
        args.width, args.height, args.fps,
        keep_audio=not args.no_audio,
        keep_ass=args.keep_ass,
    )


def _exit(code: int):
    """os._exit() pomija normalny shutdown interpretera (w tym flush stdio!),
    co jest tu celowe - po zaladowaniu modelu Whisper na CUDA zwykle
    zamkniecie (sys.exit) potrafi wywolac crash ctranslate2/CUDA na Windows
    przy sprzataniu natywnych zasobow (kod 0xC0000409 / STATUS_STACK_BUFFER_OVERRUN).
    ALE: poniewaz os._exit() pomija flush, trzeba go zrobic recznie - inaczej
    caly buforowany stdout/stderr (a wiec i log widoczny w GUI, i log w
    terminalu gdy wyjscie jest przekierowane/pipe'owane) ginie bezpowrotnie.
    (To byl realny blad wykryty podczas testow tej poprawki - bez recznego
    flush GUI w ogole nie pokazywal zadnego logu.)"""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(code)


def main():
    args = _build_arg_parser().parse_args()
    try:
        _run(args)
    except UserError as e:
        print(f"[BLAD] {e}", file=sys.stderr)
        _exit(1)
    except KeyboardInterrupt:
        print("\n[Przerwano przez uzytkownika]", file=sys.stderr)
        _exit(130)
    except Exception as e:  # noqa: BLE001 - ostatnia linia obrony, ma dac czytelny komunikat
        print(f"[BLAD] Nieoczekiwany blad: {e}", file=sys.stderr)
        _exit(1)
    _exit(0)


if __name__ == "__main__":
    main()
