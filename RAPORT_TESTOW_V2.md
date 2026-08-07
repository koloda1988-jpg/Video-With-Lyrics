# Raport z testów: make_lyricsv2.py + lyric_gui (tilt, font Anton, dwuprzebiegowa przezroczystość)

Data testów: 2026-08-06
Testowane pliki: `make_lyricsv2.py`, `lyric_gui/gui.py`, `lyric_gui/make_lyrics.py` (identyczny z `make_lyricsv2.py`), `lyric_gui/templates/index.html` — dostarczone przez Ciebie, nie pisane przeze mnie. Poniżej wyniki testów i konkretne poprawki, dostarczone jako osobne pliki `*_fixed` / `*_poprawiony`, żeby nie nadpisywać Twoich oryginałów.

## 1. Środowisko

ffmpeg i faster-whisper są zainstalowane i działają. Środowisko testowe: Linux (sandbox), CPU-only, więc ścieżka CUDA nie była testowana na realnym GPU — tylko przez analizę kodu (patrz sekcja 6e).

## 2. Co działa dobrze (potwierdzone testami)

- **Tilt (`--frz`)**: kąt 0 nie generuje żadnego tagu `\frz` (sprawdzone przez `grep -c frz` → 0), kąty 8 i -8 dają poprawne, przeciwne kierunki obrotu — potwierdzone wizualnie na wyekstrahowanych klatkach.
- **Silnik przezroczystości (dwuprzebiegowa maska luminancji + alphamerge)**: to jest realny krok naprzód względem poprzedniej wersji z green-screen + colorkey. Zmierzone odchylenie kanałów kolorów na nieprzezroczystych pikselach: **dokładnie 0.0** (idealna neutralność koloru), pełna przezroczystość w rogach (alpha=0), czyste krawędzie liter bez zielonych/kolorowych prześwitów nawet po przybliżeniu. Wyraźnie lepsze niż podejście colorkey+despill.
- **Brak dryfu klatek między przebiegami**: oba przebiegi (`_pass_display.mp4`, `_pass_matte.mp4`) mają dokładnie tę samą liczbę klatek, bo długość jest liczona raz i przekazywana jako `-t` do obu — nie ma ryzyka rozjechania się warstw.
- **Font i tilt faktycznie docierają do GUI → subprocess**: przechwycone bezpośrednio z `/proc/<pid>/cmdline` w trakcie działania: `--font Anton --max-words 6 --tilt 15` — parametry z formularza trafiają do skryptu poprawnie.

## 3. Potwierdzone błędy

| # | Błąd | Jak potwierdzony | Skutek |
|---|------|-------------------|--------|
| 1 | Nachodzące na siebie linijki | `hold_tail` (0.25s) doklejany bez ograniczenia do startu następnej linijki — w teście koniec linii 1 (`0:00:03.37`) wychodził poza start linii 2 (`0:00:03.12`) | Dwie linijki widoczne jednocześnie przez ułamek sekundy |
| 2 | Ścieżka z apostrofem łamie render | `_ff_path()` escapuje `\` i `:`, ale nie apostrof — filtr `ass=` w ffmpeg gubi się przy parsowaniu | 0-bajtowy plik wyjściowy, błąd "Unable to parse option value... as image size" |
| 3 | Brak sprzątania po przerwanym renderze | Wysłano SIGTERM w trakcie renderu — `_pass_display.mp4`/`_pass_matte.mp4` i pliki `.ass` zostały osierocone w folderze docelowym | Śmieci narastające przy każdym nieudanym/przerwanym renderze |
| 4 | Martwy kod przy liczeniu długości audio | Gałęzie `if keep_audio` / `else` liczą identyczne `ffprobe` — `dur_source` nigdzie nieużywane | Brak realnego skutku, ale myląca duplikacja |
| 5 | `sys.exit()` zamiast bezpiecznego wyjścia | Po `WhisperModel(..., device="cuda")` zwykłe zamknięcie interpretera na Windows potrafi wywołać crash ctranslate2/CUDA (kod 0xC0000409) — to dokładnie ten sam problem, który wcześniej powodował Twój crash na `male.mp3` | Proces kończy się "błędem" mimo poprawnego wygenerowania pliku |
| 6 | Domyślny font niezgodny z opisem | Skrypt: `--font` domyślnie `"Arial Black"`. GUI (`index.html`) pokazuje `"Anton"` jako wartość domyślną w polu, ale to tylko HTML — jeśli ktoś odpali sam skrypt z linii poleceń bez `--font`, dostanie Arial Black, nie Anton | Niespójność między CLI a GUI |
| 7 | Duży `--tilt` + długie linie (`--max-words`) → tekst wyjeżdża poza kadr | Zweryfikowane wizualnie: `--tilt 45 --max-words 10` i `--tilt 90` — tekst (albo jego część) renderuje się poza widocznym obszarem 1920×1080, przycięty przez krawędź klatki | Fragmenty napisów niewidoczne w finalnym wideo |
| 8 | GUI `/download/<job_id>` nie sprawdza czy render się zakończył | Pobranie pliku zaraz po starcie zadania (albo po przerwanym zadaniu) zwracało 36-bajtowy, uszkodzony `napisy.mov` bez żadnego komunikatu błędu — endpoint sprawdzał tylko `Path.exists()`, a ffmpeg tworzy plik na starcie i dopisuje w trakcie | Ryzyko pobrania niedokończonego/zepsutego pliku bez ostrzeżenia |

Błędy 1, 2, 4, 5, 6 to w praktyce te same klasy problemów, które znalazłem wcześniej w oryginalnym `make_lyrics.py` — wygląda na to, że wersja z tiltem/fontem/alphamerge została zbudowana na starej, nienaprawionej bazie, a nie na poprawionej wersji.

## 4. Ograniczenie, które warto znać (nie do końca "błąd")

Problem #7 (tilt + długie linie) nie ma prostego, w pełni poprawnego rozwiązania bez przepisania geometrii pozycjonowania w ASS — `\frz` obraca tekst wokół punktu zakotwiczenia stylu, ale nic w kodzie nie sprawdza, czy obrócony prostokąt tekstu zmieści się w kadrze. W poprawionej wersji dodałem: (a) ostrzeżenie w konsoli, gdy `|tilt| >= 20` i `max-words > 6`, (b) łagodne, automatyczne zmniejszanie fontsize dla linii dłuższych niż 4 słowa. To zmniejsza ryzyko, ale nie eliminuje go całkowicie przy skrajnych wartościach (90°). Praktyczna rada: przy `--tilt` powyżej ~20° trzymaj `--max-words` w okolicach 4–5.

## 5. Nowa funkcja: tekst piosenki jako podpowiedź dla Whispera

Zaimplementowane w `make_lyrics_v2_fixed.py` i wystawione w GUI jako pole tekstowe "Tekst piosenki (opcjonalnie)":

- `--lyrics-file` / `--lyrics-text` — tekst piosenki trafia do Whispera jako `initial_prompt` (pierwsze ~800 znaków — to praktyczny limit, dłuższy prompt i tak nie pomaga bardziej), co poprawia rozpoznawanie słownictwa/pisowni charakterystycznej dla utworu.
- Po transkrypcji: `difflib.SequenceMatcher` dopasowuje rozpoznane słowa do tekstu referencyjnego i **podmienia pisownię tylko tam, gdzie dopasowanie jest jednoznaczne** (równa liczba słów po obu stronach bloku). Znaczniki czasu zawsze zostają te, które wyznaczył Whisper z audio — tekst piosenki nie zna czasu, więc nie powinien go zgadywać.
- Test z celowo dopasowanym tekstem: poprawiono pisownię 1 z 20 słów (np. "krotki" → "krótki"). Test z niedopasowanym tekstem: 0 korekt — algorytm jest celowo konserwatywny i nie "zgaduje" na siłę, żeby nie wprowadzać błędów gorszych niż oryginalna transkrypcja.

## 6. Uwaga dot. samej poprawki (znaleziona podczas testowania własnej zmiany)

Przy naprawianiu błędu #5 (`sys.exit()` → `os._exit()`) natrafiłem po drodze na kolejny, subtelny problem: `os._exit()` pomija normalne zamykanie interpretera, co obejmuje też **flush buforów stdout/stderr**. Gdy proces jest uruchamiany przez GUI (`subprocess.Popen` z przechwyconym `stdout`) albo przez potok w terminalu, Python domyślnie buforuje wyjście blokowo (nie liniowo) — więc `os._exit()` bez ręcznego flush **całkowicie kasował cały log** przed jego wypisaniem. W GUI oznaczałoby to pusty log na żywo mimo poprawnie działającego renderu. Poprawiona wersja robi `sys.stdout.flush()` / `sys.stderr.flush()` tuż przed `os._exit()` — zweryfikowane bezpośrednim testem (log widoczny w pełni przy przekierowanym wyjściu).

## 7. Dostarczone pliki

- `make_lyricsv2_fixed.py` — poprawiona wersja CLI (wszystkie błędy z sekcji 3 naprawione + funkcja tekstu piosenki).
- `lyric_gui/gui_fixed.py` — poprawiona wersja GUI (fix `/download`, obsługa pola tekstu piosenki).
- `lyric_gui/templates/index_fixed.html` — dodane pole "Tekst piosenki" + krótka podpowiedź przy `--tilt` o ryzyku wyjechania poza kadr.
- `RAPORT_TESTOW_V2.md` — ten raport.

**Jak wdrożyć**: w folderze `lyric_gui/` podmień `make_lyrics.py` → zawartością `make_lyricsv2_fixed.py`, `gui.py` → zawartością `gui_fixed.py`, `templates/index.html` → zawartością `index_fixed.html`. Oryginały zostawiłem nietknięte, żebyś mógł łatwo porównać przed podmianą.

## 8. Co zostało świadomie pominięte

- Pełne testy na realnym GPU/CUDA (środowisko testowe nie ma GPU) — poprawka #5 jest oparta na analizie kodu i wcześniejszym, potwierdzonym u Ciebie crashu na `male.mp3`, nie na nowym teście z prawdziwą kartą.
- Automatyczna, "twarda" gwarancja że tekst przy `--tilt 90` zawsze zmieści się w kadrze — wymagałoby to policzenia rzeczywistego bounding-boxa obróconego tekstu i dynamicznego przesuwania pozycji/marginesów, co jest większą zmianą niż zakres tego testu. Zostawiłem to jako udokumentowane ograniczenie z ostrzeżeniem w konsoli.
