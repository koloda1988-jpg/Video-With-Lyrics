#!/usr/bin/env python3
"""
mcp_server.py - lokalny serwer MCP dla generatora lyric-video (make_lyrics.py)

Pozwala generowac animowane napisy (lyric video) bezposrednio z rozmowy z
Claude (Claude Desktop / Cowork) zamiast recznie w PowerShell.

INSTALACJA (Windows, PowerShell, w folderze lyric_gui):
    pip install "mcp[cli]" faster-whisper

    (ffmpeg musi byc w PATH - tak samo jak do zwyklego uzycia make_lyrics.py)

PODLACZENIE DO CLAUDE DESKTOP:
    1) Otworz plik konfiguracji: Claude Desktop -> Settings -> Developer ->
       Edit Config (albo recznie: %APPDATA%\\Claude\\claude_desktop_config.json)
    2) Dodaj wpis (podmien sciezke na swoja, z podwojnymi backslashami):

       {
         "mcpServers": {
           "lyric-video": {
             "command": "python",
             "args": ["C:\\Users\\TWOJA_NAZWA\\...\\lyric_gui\\mcp_server.py"]
           }
         }
       }

    3) Zapisz plik i zrestartuj Claude Desktop calkowicie (nie tylko okno).
    4) W nowej rozmowie narzedzia "generate_lyric_video" i "check_environment"
       powinny byc dostepne - Claude bedzie mogl je wywolywac bezposrednio.

WAZNE: ten serwer komunikuje sie z Claude przez stdio (standardowe
wejscie/wyjscie procesu) - protokolem JSON-RPC. Dlatego WSZYSTKIE print()
z make_lyrics.py sa tu przechwytywane (redirect_stdout) i zwracane jako pole
"log" w wyniku narzedzia, zamiast lecicec na prawdziwy stdout - inaczej
zepsulyby komunikacje z Claude Desktop. Nie trzeba nic z tym robic recznie,
dzieje sie to automatycznie w kazdym wywolaniu narzedzia ponizej.
"""

import contextlib
import io
import shutil
import sys
import uuid
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))

import make_lyrics as ml  # nasz (poprawiony) modul - transcribe/build_ass/render_video/UserError

# API serwera MCP w pakiecie `mcp` zmienilo nazwe klasy z FastMCP -> MCPServer
# w wersji 2.0 (uzycie zostalo identyczne, zmienila sie tylko sciezka importu
# i nazwa klasy). Probujemy nowej sciezki, a jesli ktos ma starsza wersje
# pakietu zainstalowana - spadamy na stara, zeby serwer dzialal w obu przypadkach.
try:
    from mcp.server.mcpserver import MCPServer as _MCP
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCP  # starsze wersje pakietu "mcp"

WORK_DIR = BASE_DIR / "mcp_work"
WORK_DIR.mkdir(exist_ok=True)

mcp = _MCP("lyric-video")


def _hex_to_ass(hex_color: Optional[str], default: str) -> str:
    if not hex_color:
        return default
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return default
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b}{g}{r}".upper()


@mcp.tool()
def check_environment() -> dict:
    """Sprawdza czy srodowisko jest gotowe do generowania lyric-video:
    czy ffmpeg jest w PATH, czy biblioteka faster-whisper jest zainstalowana,
    i czy CUDA (GPU) wyglada na dostepne. Wywolaj to najpierw, jesli nie masz
    pewnosci czy generate_lyric_video zadziala."""
    result = {
        "ffmpeg_found": shutil.which("ffmpeg") is not None,
        "faster_whisper_installed": False,
        "cuda_available": None,
        "cached_models": [f"{size}/{device}" for (size, device) in ml._MODEL_CACHE.keys()],
    }
    try:
        import faster_whisper  # noqa: F401
        result["faster_whisper_installed"] = True
    except ImportError:
        pass
    try:
        import ctranslate2
        result["cuda_available"] = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        result["cuda_available"] = "nieznane (nie udalo sie sprawdzic - sprobuj device=cuda i zobacz czy zadziala)"
    return result


@mcp.tool()
def generate_lyric_video(
    audio_path: str,
    output_path: Optional[str] = None,
    tilt: float = 0,
    font: str = "Anton",
    fontsize: int = 100,
    color_hex: str = "#ffffff",
    outline_hex: str = "#000000",
    alignment: int = 2,
    margin_v: int = 140,
    max_words: int = 4,
    pop_ms: int = 150,
    model: str = "small",
    device: str = "cuda",
    language: str = "pl",
    lyrics_text: Optional[str] = None,
    vad_filter: bool = False,
    no_audio: bool = False,
    keep_ass: bool = False,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
) -> dict:
    """Generuje animowany plik napisow (lyric video) z pliku audio -
    przezroczyste tlo (ProRes 4444 + alfa), gotowe do DaVinci Resolve.

    Parametry:
    - audio_path: pelna sciezka do pliku audio z wokalem (mp3/wav/...).
    - output_path: gdzie zapisac wynikowy .mov. Jesli pominiete, tworzy plik
      obok audio_path z tym samym rdzeniem nazwy + "_napisy.mov".
    - tilt: kat przechylenia calej linijki w stopniach (np. 8 albo -8).
      Duze katy (>20) razem z dlugimi liniami (max_words > 6) moga wypychac
      tekst poza kadr - trzymaj wtedy max_words nisko.
    - font: nazwa fontu zainstalowanego w systemie (np. "Anton", "Impact").
    - color_hex / outline_hex: kolory jako "#rrggbb".
    - model: model Whisper - tiny/base/small/medium/large-v3 (wiekszy = wolniejszy i dokladniejszy).
    - device: "cuda" (GPU, szybsze) albo "cpu". Przy braku GPU automatycznie
      przelacza sie na CPU.
    - language: kod jezyka nagrania (np. "pl", "en") albo "auto" dla autodetekcji.
      Zly jezyk to najczestsza przyczyna zerowej/slabej transkrypcji.
    - lyrics_text: opcjonalnie caly tekst piosenki - pomaga Whisperowi
      (podpowiedz) i koryguje pisownie juz rozpoznanych slow (nie dodaje
      slow, ktorych Whisper w ogole nie wykryl).
    - vad_filter: domyslnie WYLACZONY. Wlacz tylko dla czystej mowy bez
      muzyki - dla spiewu/rapu z podkladem potrafi wycinac wiekszosc tekstu.

    Zwraca slownik z polami: success, output_path, word_count, log (pelny
    log przebiegu), a przy bledzie: error (czytelny komunikat).
    """
    audio = Path(audio_path)
    if not audio.exists():
        return {"success": False, "error": f"Nie znaleziono pliku audio: {audio_path}"}

    if output_path:
        out = Path(output_path)
    else:
        out = WORK_DIR / f"{audio.stem}_{uuid.uuid4().hex[:6]}_napisy.mov"

    lang = None if language.lower() == "auto" else language

    lyrics = lyrics_text.strip() if lyrics_text and lyrics_text.strip() else None
    initial_prompt = " ".join(lyrics.split())[:800] if lyrics else None

    log_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(log_buffer):
            # patrz komentarz na gorze pliku - print() z make_lyrics.py NIE
            # moze lecicec na prawdziwy stdout w trakcie dzialania serwera MCP
            # (zepsulby protokol JSON-RPC ktorym Claude komunikuje sie z tym
            # procesem), wiec jest przechwytywany tutaj i zwracany jako "log".
            words = ml.transcribe(
                str(audio), model, device, lang,
                initial_prompt=initial_prompt, vad_filter=vad_filter,
            )
            if lyrics:
                words = ml.apply_lyrics_hint(words, lyrics)

            chunks = ml.group_words(words, max_words=max_words)
            common = dict(
                chunks=chunks, width=width, height=height,
                fontname=font, fontsize=fontsize,
                alignment=alignment, margin_v=margin_v,
                pop_ms=pop_ms, hold_tail=0.25, tilt=tilt,
            )
            color = _hex_to_ass(color_hex, "&H00FFFFFF")
            outline = _hex_to_ass(outline_hex, "&H00000000")
            display_content = ml.build_ass(color=color, outline_color=outline, matte=False, **common)
            matte_content = ml.build_ass(color=color, outline_color=outline, matte=True, **common)

            ml.render_video(
                display_content, matte_content, str(audio), str(out),
                width, height, fps,
                keep_audio=not no_audio,
                keep_ass=keep_ass,
            )
    except ml.UserError as e:
        return {"success": False, "error": str(e), "log": log_buffer.getvalue()}
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": f"Nieoczekiwany blad: {e}", "log": log_buffer.getvalue()}

    return {
        "success": True,
        "output_path": str(out),
        "word_count": len(words),
        "log": log_buffer.getvalue(),
    }


if __name__ == "__main__":
    mcp.run()
