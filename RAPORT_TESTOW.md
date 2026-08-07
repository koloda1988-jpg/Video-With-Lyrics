# Raport z testów `make_lyrics.py`

Data: 2026-08-06 · Środowisko testowe: Ubuntu 22.04 (sandbox), Python 3.10.12, ffmpeg 4.4.2, faster-whisper 1.2.1 (zainstalowany na potrzeby testu), model `small`, `--device cpu`.

## Środowisko

- ffmpeg: obecny w PATH, wersja 4.4.2 z `libass`, `colorkey`, `despill` — wszystko wymagane dostępne.
- faster-whisper: **nie był zainstalowany**, doinstalowany (`pip install faster-whisper`).
- Audio testowe: wygenerowane lokalnie przez gTTS (mowa PL, ~11 s) + syntetyczne warianty: krótkie (1,5 s), cisza (8 s), ton instrumentalny bez mowy (8 s).

## Wynik testu podstawowego

`python make_lyrics.py --audio test.mp3 --output test_out.mov --device cpu` → **exit 0**, plik powstał (66 MB, 11,2 s).

`ffprobe`: `pix_fmt=yuva444p12le` (kanał alfa jest, nawet lepszy niż deklarowane w kodzie 10-bit), wideo 1920x1080@30, ścieżka audio PCM 16-bit obecna, długość wideo (11,20 s) zgodna z audio (11,09 s) z dokładnością do zaokrąglenia do klatki — OK.

## Znalezione problemy

### 1. Nakładające się linijki napisów (bug, potwierdzony wizualnie)
`chunk_end = ostatnie_slowo.end + hold_tail` (domyślnie +0,25 s) nie jest przycinane do momentu startu następnej linijki. Gdy linijka kończy się z powodu limitu `--max-words` (a nie pauzy), a przerwa do kolejnego słowa jest krótsza niż `hold_tail`, dwie linijki wyświetlają się jednocześnie, nałożone na siebie w tym samym miejscu ekranu (ten sam `Alignment`/`MarginV`, libass nie robi tu automatycznego rozsuwania). W teście: linijka 1 kończy się o 0:01.55, linijka 2 zaczyna się o 0:01.30 → 0,25 s widoczne „duchy” tekstu. Potwierdzone na klatce (patrz `frame_150.png` z testu) — widać wyraźnie nałożony, nieczytelny tekst.

**Poprawka:** przycinać `chunk_end` do czasu startu kolejnej linijki (z małym marginesem). Zaimplementowane i zweryfikowane w `make_lyrics_fixed.py` — po poprawce czasy linijek się już nie nakładają.

### 2. Zielone prześwity na krawędziach liter (bug, potwierdzony pomiarem pikseli)
Piksele na częściowo przezroczystych krawędziach konturu liter mają kolor ~RGB(96,233,98) czyli czysta zieleń, mimo niskiej alfy (74–195/255). W teście 100% próbkowanych pikseli brzegowych miało wyraźną domieszkę zieleni — widoczne gołym okiem po złożeniu na magentę (zrzut w załączeniu). Przy realnym nałożeniu w DaVinci Resolve na dowolne tło da to zielone obwódki wokół napisów.

Przyczyna: `format=yuva420p` przed filtrem `ass`/`colorkey` robi subsampling chromy (4:2:0) na ostrej krawędzi zielone-tło / biały-tekst, „rozmazując” kolor zielony w piksele przejściowe, których `colorkey` (similarity 0.30, blend 0.05) nie jest w stanie w pełni wyciąć.

**Poprawka:** `format=yuva444p` (bez subsamplingu, zgodnie z docelowym `yuva444p10le`) + filtr `despill=type=green:mix=0.5:expand=0` po `colorkey`. Zmierzone efekty: odsetek pikseli brzegowych z domieszką zieleni spadł ze **100% do 0%** (średnia „nadwyżka” zieleni: +96,3 → −3,2). Uwaga: parametr `expand` musi zostać na `0` — przy `expand>0` (testowane 0.2, 0.3) despill zaczyna przyciemniać kanał G również na w pełni nieprzezroczystych, białych pikselach tekstu, zamieniając biały tekst na różowy/magenta (wykryte i poprawione podczas testów interfejsu WWW). Zaimplementowane w `make_lyrics_fixed.py`.

### 3. Ścieżki z apostrofem w nazwie całkowicie łamią render (bug, w 100% odtwarzalny)
Jeśli katalog/plik audio lub output zawiera apostrof (typowe np. w nazwach użytkowników Windows w stylu `C:\Users\Kuba's PC\...`), string filtra `ass='{ścieżka}'` w ffmpeg zostaje błędnie sparsowany — zamykający apostrof "zlewa się" z kolejną opcją filtra:

```
[ass] Unable to parse option value "0.30" as image size
Error initializing filter 'ass' with args '.../out.ass,colorkey=0x00FF00:0.30:0.05'
Render nie powiodl sie
```

Render kończy się błędem (exit 1), a w dodatku zostaje osierocony 0-bajtowy plik wyjściowy. Próba naprawy samym escapowaniem apostrofu (`'\''`, standardowa technika ffmpeg-filtergraph) **nie wystarcza** — libass ma własne parsowanie ścieżki i w testach nadal gubił apostrof (`fopen failed`).

**Poprawka (solidniejsza niż samo escapowanie):** plik `.ass` używany do renderu jest teraz zapisywany w katalogu tymczasowym o bezpiecznej, stałej nazwie (`subtitles.ass`, bez spacji/apostrofów/przecinków), niezależnie od tego, jak wygląda ścieżka podana przez użytkownika. Jeśli `--keep-ass`, plik jest kopiowany do docelowej lokalizacji dopiero po zakończonym renderze. Zweryfikowane: audio i output w katalogu z apostrofem w nazwie (`/tmp/Test's Dir/`) → **exit 0**, poprawny plik wyjściowy.

### 4. Niespójność wymaganej wersji Pythona
Docstring deklaruje „Python 3.9+”, ale `def transcribe(..., language: str | None):` używa składni PEP 604 (`X | None`), dostępnej dopiero od Pythona 3.10 (bez `from __future__ import annotations` skrypt nie wystartuje na 3.9 — `TypeError` przy definicji funkcji).

**Poprawka:** dodano `from __future__ import annotations` na górze pliku (rozwiązuje problem wstecznie) i poprawiono docstring na „Python 3.10+” dla jasności.

### 5. Brak flag CLI dla `pause_gap` i `hold_tail`
Oba parametry bezpośrednio wpływają na grupowanie linijek i długość ich wyświetlania (w tym na bug #1), ale nie były wystawione jako argumenty — zmiana wymagała edycji kodu.

**Poprawka:** dodano `--pause-gap` (domyślnie 0.7) i `--hold-tail` (domyślnie 0.25).

### 6. Ciche połykanie błędu przy czyszczeniu `.ass`
`except OSError: pass` przy `Path(ass_path).unlink()` — w testowym środowisku sandboxowym `unlink()` zwrócił `OSError: Operation not permitted`, co przeszło bez żadnego komunikatu. Na Windows analogiczna sytuacja (plik chwilowo zablokowany przez antywirusa/podgląd Eksploratora) jest częsta. Użytkownik nie dowiaduje się, że coś poszło nie tak.

**Poprawka:** w nowej wersji operacja na pliku tymczasowym jest opakowana w `try/except` z komunikatem ostrzegawczym zamiast całkowitej ciszy.

### 7. Osierocony 0-bajtowy plik `.mov` po nieudanym renderze
`ffmpeg -y` tworzy/nadpisuje plik wyjściowy zanim faili render; przy błędzie skrypt kończy działanie przez `sys.exit()`, zostawiając pusty plik, co może zmylić użytkownika.

**Poprawka:** przy błędnym renderze skrypt usuwa 0-bajtowy plik wyjściowy przed zakończeniem.

### 8. Brak sprawdzenia kodu wyjścia `ffprobe` przy liczeniu długości audio (`--no-audio`)
`float(dur.stdout.strip())` bez weryfikacji `returncode`/pustego stdout — przy problemie z odczytem pliku dałoby to nieczytelny `ValueError` zamiast sensownego komunikatu.

**Poprawka:** dodano sprawdzenie `returncode` i pustego `stdout` z czytelnym komunikatem błędu.

### 9. Martwy kod
`text = r"\N".join(parts) if False else " ".join(parts)` — pozostałość po debugowaniu, mylące dla czytającego kod (branch `if False` nigdy się nie wykona).

**Poprawka:** uproszczone do `text = " ".join(parts)`.

## Przetestowane przypadki brzegowe — podsumowanie

| Przypadek | Oryginalny skrypt | Wynik |
|---|---|---|
| Domyślne parametry, `--device cpu` | exit 0, plik OK | ✅ |
| `--no-audio` | exit 0, tylko strumień wideo | ✅ |
| `--keep-ass` | plik `.ass` zachowany, poprawna składnia ASS | ✅ (ale patrz bug #1 dot. nakładania się linijek) |
| Bardzo krótkie audio (1,5 s) | exit 0, 1 linijka | ✅ |
| Cisza (8 s) | exit 1, czytelny komunikat „Nie udalo sie wykryc zadnych slow…” | ✅ |
| Ton instrumentalny bez mowy (8 s) | exit 1, ten sam czytelny komunikat, brak halucynacji słów | ✅ |
| Nieistniejący plik wejściowy | exit 1, czytelny komunikat ze ścieżką | ✅ |
| Domyślne `--device cuda` bez GPU | poprawny fallback na CPU z komunikatem, exit 0 | ✅ |
| Ścieżka ze spacją w nazwie | exit 0 | ✅ |
| **Ścieżka z apostrofem w nazwie** | **exit 1 (render fails), 0-bajtowy plik** | ❌ → naprawione |

## Podsumowanie

Najpoważniejsze problemy to nakładające się linijki napisów przy krótkich przerwach między słowami (bezpośrednio psuje czytelność — główny cel narzędzia) oraz zielone prześwity na krawędziach liter (psuje obietnicę „bez dodatkowego keyowania” w DaVinci). Oba są w pełni naprawialne i naprawione — zmiany zweryfikowane pomiarowo (0% pikseli z domieszką zieleni po poprawce, brak nakładających się czasów w `.ass`). Awaria renderu przy apostrofie w ścieżce jest realnym ryzykiem na Windows (nazwy użytkowników) i również naprawiona przez zmianę podejścia (bezpieczny plik tymczasowy zamiast polegania na escapowaniu). Reszta to drobniejsze usterki odporności/UX (ciche błędy, martwy kod, brakujące flagi, niespójność wersji Pythona).

Poprawiona wersja skryptu: `make_lyrics_fixed.py` (w tym samym folderze) — przetestowana end-to-end na wszystkich powyższych przypadkach, w tym na ścieżce z apostrofem, i potwierdzona jako działająca.
