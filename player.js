/**
 * Video With Lyrics — player.js
 * Handles video file loading, lyrics parsing (WebVTT / LRC), and sync.
 */

const video = document.getElementById('video');
const lyricsLines = document.getElementById('lyrics-lines');
const videoFile = document.getElementById('video-file');
const lyricsFile = document.getElementById('lyrics-file');

/** @type {{ start: number, end: number, text: string }[]} */
let cues = [];
let currentActive = -1;

// ── File loaders ──────────────────────────────────────────────────────────────

videoFile.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  video.src = url;
  video.play().catch(() => {});
});

lyricsFile.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    const text = ev.target.result;
    if (file.name.endsWith('.vtt')) {
      cues = parseVTT(text);
    } else {
      cues = parseLRC(text);
    }
    renderLyrics();
  };
  reader.readAsText(file);
});

// ── Parsers ───────────────────────────────────────────────────────────────────

/**
 * Parse WebVTT text into cue objects.
 * @param {string} text
 * @returns {{ start: number, end: number, text: string }[]}
 */
function parseVTT(text) {
  const result = [];
  const lines = text.split('\n');
  let i = 0;
  while (i < lines.length) {
    const line = lines[i].trim();
    if (line.includes('-->')) {
      const [startStr, endStr] = line.split('-->').map((s) => s.trim());
      const start = vttTimeToSeconds(startStr);
      const end = vttTimeToSeconds(endStr.split(' ')[0]);
      const textLines = [];
      i++;
      while (i < lines.length && lines[i].trim() !== '') {
        textLines.push(lines[i].trim());
        i++;
      }
      if (textLines.length > 0) {
        result.push({ start, end, text: textLines.join('\n') });
      }
    }
    i++;
  }
  return result;
}

/**
 * Parse LRC lyrics text into cue objects.
 * @param {string} text
 * @returns {{ start: number, end: number, text: string }[]}
 */
function parseLRC(text) {
  const result = [];
  const lineRegex = /\[(\d{2}):(\d{2})\.(\d{2,3})\](.*)/;
  const lines = text.split('\n');
  const timed = [];

  for (const line of lines) {
    const match = line.match(lineRegex);
    if (match) {
      const minutes = parseInt(match[1], 10);
      const seconds = parseInt(match[2], 10);
      const ms = match[3].length === 2 ? parseInt(match[3], 10) * 10 : parseInt(match[3], 10);
      const time = minutes * 60 + seconds + ms / 1000;
      timed.push({ start: time, text: match[4].trim() });
    }
  }

  for (let i = 0; i < timed.length; i++) {
    const end = timed[i + 1] ? timed[i + 1].start : timed[i].start + 5;
    if (timed[i].text) {
      result.push({ start: timed[i].start, end, text: timed[i].text });
    }
  }
  return result;
}

/**
 * Convert VTT timestamp (HH:MM:SS.mmm or MM:SS.mmm) to seconds.
 * @param {string} ts
 * @returns {number}
 */
function vttTimeToSeconds(ts) {
  const parts = ts.split(':');
  if (parts.length === 3) {
    return parseInt(parts[0], 10) * 3600 + parseInt(parts[1], 10) * 60 + parseFloat(parts[2]);
  }
  return parseInt(parts[0], 10) * 60 + parseFloat(parts[1]);
}

// ── Rendering ─────────────────────────────────────────────────────────────────

function renderLyrics() {
  lyricsLines.innerHTML = '';
  currentActive = -1;
  cues.forEach((cue, index) => {
    const div = document.createElement('div');
    div.className = 'lyric-line';
    div.textContent = cue.text;
    div.dataset.index = index;
    div.addEventListener('click', () => {
      video.currentTime = cue.start;
      video.play().catch(() => {});
    });
    lyricsLines.appendChild(div);
  });
}

// ── Sync ──────────────────────────────────────────────────────────────────────

video.addEventListener('timeupdate', () => {
  const t = video.currentTime;
  let newActive = -1;

  for (let i = cues.length - 1; i >= 0; i--) {
    if (t >= cues[i].start && t < cues[i].end) {
      newActive = i;
      break;
    }
  }

  if (newActive === currentActive) return;

  const allLines = lyricsLines.querySelectorAll('.lyric-line');
  allLines.forEach((el) => el.classList.remove('active'));

  if (newActive >= 0 && allLines[newActive]) {
    allLines[newActive].classList.add('active');
    allLines[newActive].scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  currentActive = newActive;
});

// ── Load built-in demo lyrics if no video is provided ────────────────────────

async function loadDemoLyrics() {
  try {
    const res = await fetch('lyrics.vtt');
    if (!res.ok) return;
    const text = await res.text();
    cues = parseVTT(text);
    renderLyrics();
  } catch (_) {
    // No demo lyrics available; wait for user to load a file.
  }
}

loadDemoLyrics();
