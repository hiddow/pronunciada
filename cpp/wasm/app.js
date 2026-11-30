// The local page: pick a language, read a sentence, record, see the word and
// sound probabilities. Everything runs in this page. The expected sounds of
// every sentence were computed beforehand (sentences.json); the browser never
// runs a text front-end.

// Where the page gets what it does not carry itself. MODEL_URL: the 52 MB speech model (too large
// for a page asset on some hosts; it may sit on another site, fetched with CORS and no
// credentials). TARGETS_URL: the text server that turns a typed sentence into its expected sounds
// (scripts/text_targets_server.py); empty = no typing box, the page needs no server.
const MODEL_URL = 'models/model.onnx';
const TARGETS_URL = '';
const MAX_TYPED = 200;

const el = (id) => document.getElementById(id);
const CACHE = 'pronunciada-cpp-v1';
const state = {
  data: null,         // sentences.json
  lang: null,
  sentence: 0,
  consented: false,   // the visitor agreed to download the model (or it is already kept)
  typed: null,        // {text, target} of the visitor's own sentence, for the chosen language
  scorer: null,
  scorerLang: null,
  samples: null,      // Float32Array at 16 kHz of the last recording
  recorder: null,
  loadMs: null,
  ort: null,          // onnxruntime-web, when the threaded build is used
  session: null,      // its session of the speech model (shared by all languages)
  triedThreads: false,
  threads: 1,
  wave: null,         // {t0, t1, N} of the drawn waveform
  shown: null,        // {r, k}: the result and the word whose sounds are listed
};

// The threaded build needs SharedArrayBuffer, which browsers give only to a
// cross-origin isolated page. Otherwise, or if anything in it fails, the
// single-thread build is used and nothing is said about it.
async function loadThreadedRuntime(model) {
  if (!self.crossOriginIsolated) return false;
  try {
    const ort = await import('./ort/ort.wasm.min.mjs');
    const threads = Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1));
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
    state.session = await ort.InferenceSession.create(model, {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
    state.ort = ort;
    state.threads = threads;
    return true;
  } catch (e) {
    state.ort = null;
    state.session = null;
    return false;
  }
}

var Module = {
  locateFile: (path) => path,
  onRuntimeInitialized: () => start().catch((e) => status(String(e))),
};

function status(text, frac) {
  el('status').textContent = text;
  el('bar').firstElementChild.style.width = frac === undefined ? '0' : Math.round(frac * 100) + '%';
}

function mb(bytes) {
  return (bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0) + ' MB';
}

// A file from the browser's cache, downloaded (with progress) the first time.
async function fetchCached(url, label, total) {
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch (e) {
    cache = null;  // no Cache Storage (private mode, file://): plain download
  }
  const resp = await fetch(url, {mode: 'cors', credentials: 'omit'});
  if (!resp.ok) throw new Error('cannot download ' + url);
  const size = Number(resp.headers.get('content-length')) || total || 0;
  const reader = resp.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    status(`Downloading ${label}: ${mb(got)}${size ? ' of ' + mb(size) : ''}`, size ? got / size : undefined);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  if (cache) {
    try {
      await cache.put(url, new Response(out.slice()));
    } catch (e) {
      // quota: the file is used without keeping it
    }
  }
  return out;
}

async function start() {
  state.data = await (await fetch('sentences.json')).json();
  const langs = el('langs');
  for (const L of state.data.languages) {
    const o = document.createElement('option');
    o.value = L.lang;
    o.textContent = L.name;
    o.lang = L.lang;
    langs.appendChild(o);
  }
  langs.onchange = () => chooseLanguage(langs.value);
  const guess = (navigator.language || 'en').slice(0, 2);
  const first = state.data.languages.find((L) => L.lang === guess) ? guess : 'en';
  // the first visit downloads the model only after a click (phones on mobile data)
  let cached = false;
  try {
    cached = !!(await (await caches.open(CACHE)).match(MODEL_URL));
  } catch (e) {
    cached = false;
  }
  state.consented = cached;
  if (!cached) {
    // nothing is downloaded until this button is pressed; choosing a language meanwhile only
    // changes what the button will download
    const go = el('record');
    go.disabled = false;
    go.onclick = async () => {
      state.consented = true;
      go.onclick = recordClick;
      go.textContent = 'Record';
      await chooseLanguage(state.lang);
    };
    status('The model and the language file are downloaded once and kept by this browser.');
  }
  await chooseLanguage(first);
}

function downloadLabel() {
  return `Download the model (${mb(state.data.model_bytes)}) and ${language().name} (${mb(language().bundle_bytes)})`;
}

function language() {
  return state.data.languages.find((L) => L.lang === state.lang);
}

async function chooseLanguage(lang) {
  state.lang = lang;
  state.sentence = 0;
  state.typed = null;
  el('typedtext').value = '';
  el('typedtext').lang = lang;
  el('langs').value = lang;
  renderChoices();
  el('result').hidden = true;
  if (!state.consented) {
    el('record').textContent = downloadLabel();
    return;
  }
  setBusy(true);
  try {
    await loadScorer(lang);
    status('Ready. Press Record and read the sentence.');
  } finally {
    setBusy(false);
  }
}

async function loadScorer(lang) {
  if (state.scorerLang === lang) return;
  const L = language();
  const model = await fetchCached(MODEL_URL, 'the model', state.data.model_bytes);
  const bundle = await fetchCached(`models/pronunciada-${lang}.bin`, L.name, L.bundle_bytes);
  status('Loading the model…');
  await new Promise((r) => setTimeout(r, 0));
  if (state.scorer) {
    state.scorer.free();
    state.scorer = null;
  }
  const t = performance.now();
  if (!state.triedThreads) {
    state.triedThreads = true;
    await loadThreadedRuntime(model);
  }
  if (state.session) {
    try {
      state.scorer = createThreadedPronunciationScorer(Module, state.ort, state.session, bundle);
    } catch (e) {
      state.scorer = null;
    }
  }
  if (!state.scorer) {
    state.threads = 1;
    state.scorer = createPronunciationScorer(Module, model, bundle);
  }
  state.loadMs = performance.now() - t;
  state.scorerLang = lang;
}

// the sentence being read: a ready-made one, or the visitor's own (state.sentence === -1)
function current() {
  return state.sentence === -1 && state.typed ? state.typed : language().sentences[state.sentence];
}

function renderChoices() {
  const L = language();
  const c = el('choices');
  c.textContent = '';
  const choose = (k) => {
    state.sentence = k;
    renderChoices();
    el('result').hidden = true;
    el('again').hidden = !state.samples;
  };
  L.sentences.forEach((s, k) => {
    const b = document.createElement('button');
    b.textContent = String(k + 1);
    b.setAttribute('aria-label', 'Sentence ' + (k + 1));
    b.setAttribute('aria-pressed', String(k === state.sentence));
    b.onclick = () => choose(k);
    c.appendChild(b);
  });
  if (state.typed) {
    const b = document.createElement('button');
    b.textContent = 'Yours';
    b.setAttribute('aria-pressed', String(state.sentence === -1));
    b.onclick = () => choose(-1);
    c.appendChild(b);
  }
  el('sentence').textContent = current().text;
  el('sentence').lang = L.lang;
}

// ---- the visitor's own sentence: only the text goes to the server

function typedMessage(text, bad) {
  const m = el('typedmsg');
  m.textContent = text;
  m.classList.toggle('bad', !!bad);
}

el('typed').hidden = !TARGETS_URL;
el('leadtyped').hidden = !TARGETS_URL;
el('typedtext').maxLength = MAX_TYPED;
el('typed').onsubmit = async (e) => {
  e.preventDefault();
  const text = el('typedtext').value.trim();
  if (!text) return;
  if ([...text].length > MAX_TYPED) {
    typedMessage(`Please keep it under ${MAX_TYPED} characters.`, true);
    return;
  }
  const lang = state.lang;
  const button = el('typedgo');
  button.disabled = true;
  typedMessage('Looking up the sounds of your sentence…');
  try {
    const target = await requestTarget(TARGETS_URL, text, lang, {
      onSlow: () => typedMessage('Still waiting for the server; the first answer can take a few seconds…'),
    });
    if (state.lang !== lang) return;  // the language changed meanwhile
    state.typed = {text, target};
    state.sentence = -1;
    renderChoices();
    el('result').hidden = true;
    el('again').hidden = !state.samples;
    typedMessage('');
  } catch (err) {
    typedMessage(err.kind === 'rejected' ? `This sentence cannot be used: ${err.message}.`
                 : err.kind === 'timeout' ? 'The server did not answer in time. Please try again; the sample sentences still work.'
                 : 'The sentence server could not be reached. The sample sentences still work.', true);
  } finally {
    button.disabled = false;
  }
};

function setBusy(busy) {
  el('record').disabled = busy || !navigator.mediaDevices;
  el('measure').disabled = busy;
  el('again').disabled = busy || !state.samples;
}

// Any audio the browser can decode -> mono 16 kHz Float32Array
async function decode(arrayBuffer) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audio = await ctx.decodeAudioData(arrayBuffer);
  ctx.close();
  const frames = Math.ceil(audio.duration * 16000);
  const off = new OfflineAudioContext(1, frames, 16000);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0).slice();
}

async function recordClick() {
  if (state.recorder) {
    state.recorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: true}});
  } catch (e) {
    status('The microphone is not available: ' + e.message);
    return;
  }
  const chunks = [];
  const rec = new MediaRecorder(stream);
  state.recorder = rec;
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    state.recorder = null;
    el('record').textContent = 'Record';
    el('record').classList.remove('rec');
    state.samples = await decode(await new Blob(chunks).arrayBuffer());
    score();
  };
  rec.start();
  el('record').textContent = 'Stop';
  el('record').classList.add('rec');
  status('Recording… press Stop when you have finished.');
}
el('record').onclick = recordClick;

el('file').onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  state.samples = await decode(await f.arrayBuffer());
  score();
};

el('again').onclick = () => score();

function grade(p) {
  return p >= 0.8 ? 'good' : p >= 0.5 ? 'mid' : 'bad';
}

function pct(p) {
  return Math.round(p * 100) + '%';
}

async function score() {
  const L = language();
  const s = current();
  status('Scoring…');
  await new Promise((r0) => setTimeout(r0, 0));
  const t = performance.now();
  const r = await state.scorer.score(state.samples, 16000, s.target, 0.5);
  const ms = performance.now() - t;
  el('again').hidden = false;
  el('again').disabled = false;
  if (r.error) {
    status(r.error);
    return;
  }
  const sec = state.samples.length / 16000;
  status(`${sec.toFixed(1)} s of speech scored in ${Math.round(ms)} ms.` + (r.warnings.length ? ' ' + r.warnings.join('; ') + '.' : ''));
  el('result').hidden = false;
  el('sentprob').textContent = pct(r.prob);
  const sc = el('scores');
  sc.textContent = '';
  if (r.scores) {
    for (const [k, name] of [['accuracy', 'Accuracy'], ['fluency', 'Fluency'], ['prosodic', 'Prosody'], ['total', 'Total']]) {
      const d = document.createElement('div');
      d.className = 'kpi';
      const label = document.createElement('span');
      label.textContent = name;
      const b = document.createElement('b');
      b.textContent = (r.scores[k] * 10).toFixed(1);
      const unit = document.createElement('small');
      unit.textContent = 'out of 10';
      d.append(label, b, unit);
      sc.appendChild(d);
    }
  }
  drawWave(r);
  const words = el('words');
  words.textContent = '';
  let weakest = 0;
  r.words.forEach((w, k) => {
    if (w.prob < r.words[weakest].prob) weakest = k;
    const b = document.createElement('button');
    b.className = 'word ' + grade(w.prob);
    const t1 = document.createElement('b');
    t1.textContent = w.text;
    t1.lang = L.lang;
    const t2 = document.createElement('span');
    t2.textContent = pct(w.prob) + (w.omitted ? ' · not said' : '');
    b.append(t1, t2);
    b.onclick = () => showWord(r, k);
    words.appendChild(b);
  });
  showWord(r, weakest);
}

// The recording as bars, from just before the first sound to just after the last one.
function drawWave(r) {
  const svg = el('wave');
  svg.textContent = '';
  state.wave = null;
  const phones = r.words.flatMap((w) => w.phones);
  if (!phones.length) return;
  const N = 150, H = 110, sr = 16000;
  const t0 = Math.max(0, phones[0].start - 0.1);
  const t1 = Math.min(state.samples.length / sr, phones[phones.length - 1].end + 0.1);
  const level = [];
  let peak = 1e-6;
  for (let i = 0; i < N; i++) {
    const a = Math.floor((t0 + (t1 - t0) * i / N) * sr);
    const b = Math.max(a + 1, Math.floor((t0 + (t1 - t0) * (i + 1) / N) * sr));
    let m = 0;
    for (let k = a; k < b && k < state.samples.length; k++) m = Math.max(m, Math.abs(state.samples[k]));
    level.push(m);
    peak = Math.max(peak, m);
  }
  svg.setAttribute('viewBox', `0 0 ${N * 6} ${H}`);
  for (let i = 0; i < N; i++) {
    const h = Math.max(3, Math.pow(level[i] / peak, 0.7) * H);
    const bar = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bar.setAttribute('x', i * 6);
    bar.setAttribute('y', (H - h) / 2);
    bar.setAttribute('width', 3);
    bar.setAttribute('height', h);
    bar.setAttribute('rx', 1.5);
    svg.appendChild(bar);
  }
  state.wave = {t0, t1, N};
}

// when a word was said: from its first sound to its last
function span(w) {
  return w.phones.length ? [w.phones[0].start, w.phones[w.phones.length - 1].end] : null;
}

let player = null;
el('playword').onclick = () => {
  const shown = state.shown;
  const at = shown && span(shown.r.words[shown.k]);
  if (!at || !state.samples) return;
  const a = Math.max(0, Math.floor((at[0] - 0.12) * 16000));
  const b = Math.min(state.samples.length, Math.ceil((at[1] + 0.12) * 16000));
  if (b <= a) return;
  player = player || new (window.AudioContext || window.webkitAudioContext)();
  const buffer = player.createBuffer(1, b - a, 16000);
  buffer.copyToChannel(state.samples.subarray(a, b), 0);
  const source = player.createBufferSource();
  source.buffer = buffer;
  source.connect(player.destination);
  source.start();
};

function showWord(r, k) {
  [...el('words').children].forEach((b, j) => b.setAttribute('aria-pressed', String(j === k)));
  state.shown = {r, k};
  el('wordname').textContent = r.words[k].text;
  el('wordname').lang = state.lang;
  const at = span(r.words[k]);
  el('playword').hidden = !at;
  if (state.wave) {
    const {t0, t1, N} = state.wave;
    [...el('wave').children].forEach((bar, i) => {
      const t = t0 + (t1 - t0) * (i + 0.5) / N;
      bar.classList.toggle('on', !!at && t >= at[0] && t <= at[1]);
    });
  }
  const body = el('sounds');
  body.textContent = '';
  for (const p of r.words[k].phones) {
    const tr = document.createElement('tr');
    // the exact sound heard is not shown (only the two-sound check may be, once it is ported)
    const cells = [[p.ipa, 'ipa'], [pct(p.prob), 'prob'], [p.start.toFixed(2) + ' s', 'num'], [p.end.toFixed(2) + ' s', 'num']];
    for (const [text, cls] of cells) {
      const td = document.createElement('td');
      td.className = cls;
      if (cls === 'prob') {
        // the probability as a short bar and a figure
        const track = document.createElement('span');
        track.className = 'pbar';
        const fill = document.createElement('i');
        fill.style.width = Math.round(p.prob * 100) + '%';
        track.appendChild(fill);
        const figure = document.createElement('span');
        figure.textContent = text;
        td.append(track, figure);
      } else {
        td.textContent = text;
      }
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}

// ---- "measure this device"

function readWave(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let i = 12, bits = 16, format = 1;
  while (i + 8 <= bytes.length) {
    const id = String.fromCharCode(bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]);
    const len = v.getUint32(i + 4, true);
    if (id === 'fmt ') {
      format = v.getUint16(i + 8, true);
      bits = v.getUint16(i + 22, true);
    } else if (id === 'data') {
      const n = Math.floor(Math.min(len, bytes.length - i - 8) / (bits / 8));
      const out = new Float32Array(n);
      for (let k = 0; k < n; k++) {
        out[k] = format === 3 ? v.getFloat32(i + 8 + 4 * k, true) : v.getInt16(i + 8 + 2 * k, true) / 32768;
      }
      return out;
    }
    i += 8 + len + (len & 1);
  }
  throw new Error('not a WAVE file');
}

el('measure').onclick = async () => {
  setBusy(true);
  try {
    const lang = state.lang;
    const wav = readWave(new Uint8Array(await (await fetch(`samples/${lang}.wav`)).arrayBuffer()));
    const target = await (await fetch(`samples/${lang}.target.json`)).text();
    status('Measuring…');
    await new Promise((r) => setTimeout(r, 30));
    await state.scorer.score(wav, 16000, target, 0.5);  // warm-up
    const times = [];
    for (let k = 0; k < 5; k++) {
      const t = performance.now();
      const r = await state.scorer.score(wav, 16000, target, 0.5);
      times.push(performance.now() - t);
      if (r.error) throw new Error(r.error);
      status(`Measuring… ${k + 1} of 5`, (k + 1) / 5);
      await new Promise((r2) => setTimeout(r2, 0));
    }
    times.sort((a, b) => a - b);
    const med = times[2];
    const sec = wav.length / 16000;
    const facts = [
      ['Time to score it', `${Math.round(med)} ms (median of 5; fastest ${Math.round(times[0])}, slowest ${Math.round(times[4])})`],
      ['Recording', `${sec.toFixed(1)} s, ${language().name}`],
      ['Faster than real time', (sec * 1000 / med).toFixed(1) + ' ×'],
      ['Loading the model', state.loadMs ? Math.round(state.loadMs) + ' ms' : 'n/a'],
      ['Speech model', state.threads > 1 ? `${state.threads} threads` : 'one thread'],
      ['Memory used by the page', mb(Module.HEAPU8.buffer.byteLength) + (state.session ? ' plus the speech model\'s runtime' : '')],
      ['Device memory', navigator.deviceMemory ? `${navigator.deviceMemory} GB (as the browser reports it)` : 'not reported by this browser'],
      ['Processor threads', navigator.hardwareConcurrency ? String(navigator.hardwareConcurrency) : 'not reported'],
      ['Browser', navigator.userAgent],
    ];
    const dl = el('measured');
    dl.textContent = '';
    for (const [k, v] of facts) {
      const row = document.createElement('div');
      const dt = document.createElement('dt');
      dt.textContent = k;
      const dd = document.createElement('dd');
      dd.textContent = v;
      row.append(dt, dd);
      dl.appendChild(row);
    }
    dl.hidden = false;
    status('Measured.');
  } catch (e) {
    status('The measurement failed: ' + e.message);
  } finally {
    setBusy(false);
  }
};
