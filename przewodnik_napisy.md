# Napisy z dokładnością karaoke — przewodnik wdrożeniowy

Wnioski z realnego przypadku: utwór rapowy 3:19, 408 słów, wynik 100% słów
zsynchronizowanych pomiarowo, rozdzielczość ~20 ms.

---

## 1. Zasada nadrzędna: ASR ≠ alignment

To są **dwa osobne problemy** i najczęstszy błąd to rozwiązywanie ich jednym narzędziem.

| | Pytanie | Narzędzie | Dokładność czasu |
|---|---|---|---|
| **ASR** | „jakie słowa padły?" | Whisper, Deepgram, AssemblyAI | ±100–300 ms, potrafi dryfować o sekundy |
| **Forced alignment** | „kiedy padło *to* słowo?" | CTC aligner (MMS_FA, wav2vec2) | ~20 ms (1 klatka modelu) |

Whisper wylicza timestampy z cross-attention (DTW) — to heurystyka, nie pomiar.
W testowym utworze mediana błędu wynosiła 0,36 s, ale w bridge'u i outro **dryf sięgał 11 s**.

**Zawsze puszczaj wynik ASR jeszcze raz przez forced aligner.** Nawet jeśli tekst
pochodzi z Whispera, samo wyrównanie go alignerem daje skok jakości.

---

## 2. Architektura pipeline'u

```
audio wejściowe
   │
   ├─[1] dekodowanie      ffmpeg → WAV 16 kHz mono
   │
   ├─[2] separacja wokalu  Demucs (htdemucs)     ← tylko dla muzyki, ale kluczowe
   │
   ├─[3] tekst
   │      ├── masz lyrics? → użyj ich, POMIŃ ASR
   │      └── nie masz?    → Whisper / WhisperX
   │
   ├─[4] forced alignment  torchaudio MMS_FA + forced_align()
   │
   ├─[5] post-processing   monotoniczność, min. czas, snap do klatek
   │
   ├─[6] walidacja         confidence, flagowanie do przeglądu
   │
   └─[7] eksport           ASS (\k) / Enhanced LRC / SRT / WebVTT
```

---

## 3. Krok po kroku

### [1] Dekodowanie — nie ufaj metadanym

W testowym pliku kontener MP3 deklarował **312 s, a realny strumień miał 199,68 s.**
Aplikacja licząca na metadanych rozjechałaby wszystko.

```bash
ffmpeg -i in.mp3 -vn -ac 1 -ar 16000 -c:a pcm_s16le out.wav
```

Długość licz **z liczby zdekodowanych próbek**, nie z `format=duration`.
Dodatkowo `-vn` jest konieczne — okładka jako strumień mjpeg potrafi mylić parsery.

### [2] Separacja wokalu — największy pojedynczy zysk dla muzyki

Aligner słucha też perkusji i basu. Odseparowanie wokalu radykalnie poprawia wynik.

```bash
pip install demucs
demucs --two-stems=vocals -n htdemucs utwor.mp3   # → vocals.wav + no_vocals.wav
```

Aligner karm **vocals.wav**, a czasy stosuj do oryginału. Alternatywy: MDX-Net,
Spleeter (starszy, szybszy, gorszy). Dla czystej mowy — pomiń ten krok.

### [3] Tekst

Jeśli użytkownik ma tekst (wklejony, z bazy, z metadanych pliku) — **nie używaj ASR w ogóle.**
Zero przekręceń, zero halucynacji, aligner tylko dokłada czasy.

Jeśli ASR jest konieczny — `faster-whisper` (CTranslate2, ~4× szybszy od referencyjnego)
albo od razu **WhisperX**, który ma alignment wbudowany.

### [4] Forced alignment — sedno

```python
import torch, torchaudio

bundle = torchaudio.pipelines.MMS_FA          # 1100+ języków, w tym polski
model  = bundle.get_model().eval()
DICT   = bundle.get_dict()

with torch.inference_mode():
    emission, _ = model(waveform)             # [1, frames, vocab]

tokens = torch.tensor([[DICT[c] for c in tekst_znormalizowany]])
aligned, scores = torchaudio.functional.forced_align(emission, tokens, blank=0)
```

`scores.exp()` to prawdopodobieństwo per token — **używaj tego jako confidence**.

**Normalizacja tekstu — tu się najłatwiej przewrócić.** Słownik zna tylko litery
i apostrof. Musisz rozwinąć liczby („99" → „ninetynine"), usunąć interpunkcję,
zdjąć diakrytykę zgodnie z wymogami modelu. To był realny bug w moim przebiegu.

**Długie audio dziel na okna 30–40 s**, cięte w przerwach między liniami, nie w środku
słowa. Attention jest kwadratowe — 200 s naraz zabije pamięć.

**Znany bias CTC:** model jest „peaky" — emituje ostre piki. Początki słów wychodzą
dokładnie, końce są rozmyte. Popraw to, ustawiając koniec słowa jako punkt pośredni
między ostatnią klatką słowa N a pierwszą klatką N+1.

### Alternatywy dla alignera

| Narzędzie | Kiedy |
|---|---|
| **WhisperX** | najszybszy start — VAD + Whisper + wav2vec2 alignment + diaryzacja w jednym |
| **torchaudio MMS_FA** | pełna kontrola, wielojęzyczność, masz własny tekst |
| **Montreal Forced Aligner** | najdokładniejszy dla czystej mowy, wymaga słownika fonetycznego |
| **NeMo Forced Aligner** | ekosystem NVIDIA, dobre modele PL |
| **ElevenLabs Scribe / Deepgram / AssemblyAI** | API, word-level timing bez hostowania |

### [5] Post-processing

- **Monotoniczność** — wymuś twardo, `start[i] >= start[i-1]`. Aligner potrafi
  wyprodukować mikroinwersje.
- **Minimalny czas ekspozycji** — linia min. 0,8–1,0 s, nawet jeśli tekst jest krótki.
- **Prędkość czytania** — maks. ~17–20 znaków/s, maks. 42 znaki w linii, maks. 2 linie
  (standardy Netflix/BBC). Jeśli przekracza — dziel linię.
- **Snap do klatek wideo** — zaokrąglaj do `1/fps` (23.976 / 25 / 30). Napis zaczynający
  się w połowie klatki miga.
- **Lead-in dla karaoke** — podświetlaj słowo **50–80 ms przed** faktycznym onsetem.
  Percepcyjnie „równo" wygląda lekko wcześniej; idealnie zsynchronizowane wydaje się spóźnione.

### [6] Walidacja — buduj to od początku, nie na końcu

Sygnały ostrzegawcze, które realnie wyłapały błędy:

- **Pętla halucynacyjna ASR** — Whisper zapętlił „call it, call it, call it…" przez 27 s
  i połknął całą zwrotkę. Wykrywaj przez powtórzone n-gramy oraz
  `compression_ratio_threshold` (ustaw ~2.0 i włącz temperature fallback).
- **Niskie confidence** — agreguj `scores` per linia, flaguj poniżej progu do przeglądu.
- **Podejrzane czasy trwania** — słowo > 1,5 s to albo przeciągana nuta, albo błąd.
  Słowo < 0,03 s podobnie. W moim przebiegu wszystkie długie wypadły na końcach linii
  refrenu — czyli poprawnie.
- **Pokrycie** — ile % słów dostało czas z pomiaru, a ile z interpolacji.
  Pokazuj tę liczbę użytkownikowi. Poniżej ~90% wynik jest niepewny.

### [7] Eksport

| Format | Karaoke per słowo | Zastosowanie |
|---|---|---|
| **ASS/SSA** | tak — tagi `\k`, `\kf`, `\ko` | **wypalanie w wideo przez ffmpeg/libass — to jest twój format** |
| **Enhanced LRC** | tak — `<mm:ss.xx>` | odtwarzacze muzyczne, karaoke |
| **WebVTT** | tak — timestampy śródtekstowe | web, `<track>` w HTML5 |
| **SRT** | nie, tylko linie | uniwersalny, YouTube, montaż |

Wypalenie z karaoke:

```bash
ffmpeg -i video.mp4 -vf "ass=napisy.ass" -c:a copy out.mp4
```

`\k` wypełnia sylabę skokowo, `\kf` płynnym przesuwem (ładniejsze dla śpiewu).

---

## 4. Realistyczne oczekiwania

- **Mowa czysta** — 95%+ słów w granicy błędu 50 ms, praktycznie bezobsługowo.
- **Śpiew z podkładem** — po separacji wokalu ~90–100% pokrycia. Przeciągane nuty
  i wokalizy zawsze będą wymagały ludzkiego oka.
- **Chóry, nakładające się głosy, ad-liby** — aligner tu przegrywa. Zaplanuj UI
  do ręcznej korekty; nie obiecuj pełnej automatyzacji.

Zbuduj **edytor timingu z falą audio i możliwością przeciągania granic słów**.
Nawet przy 95% skuteczności użytkownik potrzebuje poprawić te 5% — i to ten edytor
zdecyduje, czy aplikacja jest używalna.

---

## 5. Minimalny stack na start

```
ffmpeg              dekodowanie
demucs              separacja wokalu (muzyka)
faster-whisper      ASR gdy brak tekstu
torchaudio          forced alignment (MMS_FA)
pysubs2             zapis ASS/SRT/VTT
```

Jeśli chcesz najszybszy działający prototyp: **WhisperX + Demucs**, potem podmień
warstwę alignmentu na własną, gdy zaczniesz walczyć o ostatnie procenty.
