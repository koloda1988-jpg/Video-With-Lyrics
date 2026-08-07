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
    - naprawiono UnicodeDecodeError przy odczycie stdout/stderr ffmpeg/ffprobe
      na Windows z kodowaniem systemowym innym niz UTF-8 (np. cp1250 na
      polskim Windows) - wymuszone encoding="utf-8", errors="replace"
    - dodano cache modeli Whisper (_MODEL_CACHE) - wydajnosc przy wielu
      wywolaniach w tym samym procesie (np. serwer MCP) i dodatkowa ochrona
      przed crashem CUDA (model nigdy nie jest jawnie niszczony w trakcie
      dzialania procesu)
    - domyslnie wylaczony VAD (vad_filter) - na nagraniach spiewu/rapu z
      mocnym podkladem muzycznym potrafil wycinac wiekszosc tekstu (opcja
      --vad-filter zeby wlaczyc z powrotem dla czystej mowy bez muzyki)
"""

import argparse
import difflib
import os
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
                    words.append({"text": text, "start": w.start, "end": w.end})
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
    for idx, chunk in enumerate(chunks):
        chunk_start = chunk[0]["start"]
        chunk_end = chunk[-1]["end"] + hold_tail

        # FIX: bez tego dwie kolejne linijki potrafily sie nachodzic w
        # czasie, gdy hold_tail (0.25s) wchodzil w start nastepnej linijki
        # (np. przy krotkich pauzach miedzy wersami).
        if idx + 1 < len(chunks):
            next_start = chunks[idx + 1][0]["start"]
            chunk_end = min(chunk_end, next_start - 0.02)
        chunk_end = max(chunk_end, chunk_start + 0.05)

        parts = []
        if tilt:
            parts.append(f"{{\\frz{tilt}}}")

        eff_fontsize = _fit_fontsize(fontsize, len(chunk))
        if eff_fontsize != fontsize:
            parts.append(f"{{\\fs{eff_fontsize}}}")

        for w in chunk:
            rel_start_ms = max(0, int((w["start"] - chunk_start) * 1000))
            rel_pop_end_ms = rel_start_ms + pop_ms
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
    p.add_argument("--alignment", type=int, default=2, help="Pozycja ASS: 2=dol-srodek, 5=srodek ekranu")
    p.add_argument("--margin-v", type=int, default=140, help="Margines pionowy od dolu/gory (px)")
    p.add_argument("--max-words", type=int, default=4, help="Ile slow max w jednej linijce")
    p.add_argument("--pop-ms", type=int, default=150, help="Czas trwania animacji pop-in (ms)")
    p.add_argument("--tilt", type=float, default=0, help="Staly kat przechylenia calej linijki w stopniach (np. 8 lub -8), styl 'diagonal lyric video'")
    p.add_argument("--lyrics-file", default=None, help="Plik .txt z tekstem piosenki - pomaga Whisperowi (initial_prompt) i koryguje pisownie rozpoznanych slow")
    p.add_argument("--lyrics-text", default=None, help="Tekst piosenki podany bezposrednio jako string (alternatywa dla --lyrics-file, wygodne np. z GUI)")
    p.add_argument("--no-audio", action="store_true", help="Nie dolaczaj sciezki audio do wyniku (samo wideo)")
    p.add_argument("--keep-ass", action="store_true", help="Zachowaj wygenerowane pliki .ass do podejrzenia/edycji")
    p.add_argument("--vad-filter", action="store_true", help="Wlacz filtr ciszy (VAD) przed transkrypcja - dobre dla czystej mowy bez muzyki, ALE potrafi wycinac spiew/rap z mocnym podkladem muzycznym (domyslnie wylaczone)")
    return p


def _run(args):
    audio_path = str(Path(args.audio).resolve())
    if not Path(audio_path).exists():
        raise UserError(f"Nie znaleziono pliku audio: {audio_path}")

    language = None if args.language.lower() == "auto" else args.language

    lyrics_text = None
    if args.lyrics_file:
        lp = Path(args.lyrics_file)
        if not lp.exists():
            raise UserError(f"Nie znaleziono pliku z tekstem piosenki: {lp}")
        lyrics_text = lp.read_text(encoding="utf-8", errors="ignore").strip()
    elif args.lyrics_text:
        lyrics_text = args.lyrics_text.strip()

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

    words = transcribe(audio_path, args.model, args.device, language,
                        initial_prompt=initial_prompt, vad_filter=args.vad_filter)

    if lyrics_text:
        print("[2/4] Dopasowywanie transkrypcji do podanego tekstu piosenki...")
        words = apply_lyrics_hint(words, lyrics_text)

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
