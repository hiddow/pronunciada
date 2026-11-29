// The demo page: get a recording as 16 kHz mono samples, score it against the
// target in the text box, show the result. All of it runs in this page.

const el = (id) => document.getElementById(id);
let scorer = null;
let samples = null;  // Float32Array at 16 kHz
let recorder = null;

// The Emscripten module is configured before pronunciada-wasm-main.js loads.
var Module = {
  // the model and the data files are in pronunciada-wasm-main.data
  locateFile: (path) => path,
  setStatus: (text) => {
    if (text) el('status').textContent = text;
  },
  onRuntimeInitialized: () => {
    try {
      scorer = createPronunciationScorer(Module, {});
      el('status').textContent = 'Ready (' + scorer.language + ').';
      el('sample').disabled = false;
      el('record').disabled = !navigator.mediaDevices;
      refresh();
    } catch (e) {
      el('status').textContent = String(e);
    }
  },
};

function refresh() {
  el('score').disabled = !(scorer && samples && el('target').value.trim());
}

// Any audio the browser can decode -> mono 16 kHz Float32Array
async function decode(arrayBuffer) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audio = await ctx.decodeAudioData(arrayBuffer);
  ctx.close();
  const frames = Math.ceil(audio.duration * 16000);
  const offline = new OfflineAudioContext(1, frames, 16000);
  const src = offline.createBufferSource();
  src.buffer = audio;
  src.connect(offline.destination);
  src.start();
  const out = await offline.startRendering();
  return out.getChannelData(0).slice();
}

async function setAudio(arrayBuffer, name) {
  samples = await decode(arrayBuffer);
  el('audio-name').textContent = name + ' (' + (samples.length / 16000).toFixed(1) + ' s)';
  refresh();
}

el('sample').onclick = async () => {
  // the sample files are in the module's file system
  const wav = Module.FS.readFile('./sample.wav');
  el('target').value = Module.FS.readFile('./sample.target.json', {encoding: 'utf8'});
  await setAudio(wav.buffer.slice(wav.byteOffset, wav.byteOffset + wav.byteLength), 'sample.wav');
};

el('file').onchange = async (e) => {
  const f = e.target.files[0];
  if (f) await setAudio(await f.arrayBuffer(), f.name);
};

el('record').onclick = async () => {
  if (recorder) {
    recorder.stop();
    return;
  }
  const stream = await navigator.mediaDevices.getUserMedia({audio: true});
  const chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    recorder = null;
    el('record').textContent = 'Record';
    await setAudio(await new Blob(chunks).arrayBuffer(), 'your recording');
  };
  recorder.start();
  el('record').textContent = 'Stop';
};

el('target').oninput = refresh;

function grade(p) {
  return p >= 0.8 ? 'good' : p >= 0.5 ? 'mid' : 'bad';
}

function showSounds(word) {
  const body = el('sounds');
  body.textContent = '';
  for (const p of word.phones) {
    const tr = document.createElement('tr');
    const cells = [p.ipa, p.prob.toFixed(2), p.start.toFixed(2) + ' s', p.end.toFixed(2) + ' s',
                   p.heard === null ? '' : (p.heard === '' ? 'nothing' : p.heard)];
    for (const c of cells) {
      const td = document.createElement('td');
      td.textContent = c;
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}

el('score').onclick = () => {
  const t0 = performance.now();
  const r = scorer.score(samples, 16000, el('target').value, parseFloat(el('strictness').value));
  const ms = performance.now() - t0;
  if (r.error) {
    el('status').textContent = r.error;
    return;
  }
  el('status').textContent = 'Scored in ' + ms.toFixed(0) + ' ms (' +
      (samples.length / 16 / ms).toFixed(1) + ' times faster than real time).';
  el('result').hidden = false;
  el('sentence').textContent = 'Sentence ' + r.prob.toFixed(2);
  const words = el('words');
  words.textContent = '';
  r.words.forEach((w) => {
    const d = document.createElement('div');
    d.className = 'word ' + grade(w.prob);
    const b = document.createElement('b');
    b.textContent = w.text;
    const s = document.createElement('span');
    s.textContent = w.prob.toFixed(2) + (w.omitted ? ' · not said' : '');
    d.append(b, s);
    d.onclick = () => showSounds(w);
    words.appendChild(d);
  });
  // open on the weakest word
  showSounds(r.words.reduce((a, b) => (b.prob < a.prob ? b : a)));
};
