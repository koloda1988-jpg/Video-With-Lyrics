from pathlib import Path
import statistics
import subprocess
import re
import make_lyrics as ml


def first_nonsilence(audio_path: str) -> float | None:
    cmd = [
        "ffmpeg", "-i", audio_path,
        "-af", "silencedetect=noise=-35dB:d=0.12",
        "-f", "null", "-",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = p.stderr
    m = re.search(r"silence_end:\s*([0-9.]+)", text)
    if m:
        return float(m.group(1))
    return None


def summarize(words: list[dict], label: str, onset: float | None):
    starts = [w["start"] for w in words]
    durs = [max(0.0, w["end"] - w["start"]) for w in words]
    probs = [float(w.get("probability", 0.0) or 0.0) for w in words]
    low = sum(1 for p in probs if p < 0.35)
    print(f"[{label}] words={len(words)} first={min(starts):.3f}s median_start={statistics.median(starts):.3f}s")
    print(f"[{label}] median_dur={statistics.median(durs):.3f}s low_conf(<0.35)={low}/{len(words)}")
    if onset is not None:
        early = sum(1 for s in starts if s < onset - 0.08)
        print(f"[{label}] first_non_silence={onset:.3f}s early_words(before onset-80ms)={early}")


def main():
    audio = Path("..") / "male.mp3"
    if not audio.exists():
        raise SystemExit(f"missing {audio}")

    onset = first_nonsilence(str(audio))
    for vad in (False, True):
        words = ml.transcribe(str(audio), "tiny", "cpu", "en", vad_filter=vad)
        summarize(words, f"vad={vad}", onset)


if __name__ == "__main__":
    main()
