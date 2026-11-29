// Technical check of the WebAssembly build: score the test clips and compare
// every number with what the native C++ tool gave for the same files.
// Runs in a browser (selftest.html) and under Node:
//
//   node selftest.js            (in the folder with pronunciada-wasm-main.js)
//
// The test files are made by scripts/cpp_wasm_selftest_data.py (tests/manifest.json).

const IS_NODE = typeof window === 'undefined';
const TOL = 1e-4;

async function readBytes(path) {
  if (IS_NODE) return new Uint8Array(require('fs').readFileSync(path));
  const r = await fetch(path);
  if (!r.ok) throw new Error('cannot fetch ' + path);
  return new Uint8Array(await r.arrayBuffer());
}

async function readText(path) {
  return new TextDecoder().decode(await readBytes(path));
}

// 32-bit float or 16-bit PCM mono WAVE -> Float32Array (no resampling)
function parseWave(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let i = 12, format = 0, bits = 0, rate = 0;
  while (i + 8 <= bytes.length) {
    const id = String.fromCharCode(bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]);
    const len = v.getUint32(i + 4, true);
    if (id === 'fmt ') {
      format = v.getUint16(i + 8, true);
      rate = v.getUint32(i + 12, true);
      bits = v.getUint16(i + 22, true);
    } else if (id === 'data') {
      const n = Math.min(len, bytes.length - i - 8) / (bits / 8);
      const out = new Float32Array(n);
      for (let k = 0; k < n; k++) {
        out[k] = format === 3 ? v.getFloat32(i + 8 + 4 * k, true) : v.getInt16(i + 8 + 2 * k, true) / 32768;
      }
      return {samples: out, rate};
    }
    i += 8 + len + (len & 1);
  }
  throw new Error('no data chunk');
}

// largest absolute difference over every compared number; mismatches of text
function compare(a, b) {
  let max = 0, over = 0, values = 0, other = 0, where = '';
  let field = '';
  const num = (x, y) => {
    if (x === undefined && y === undefined) return;
    if (x === undefined || y === undefined) { other++; return; }
    const d = Math.abs(x - y);
    values++;
    if (d > max) {
      max = d;
      where = field;
    }
    if (d > TOL) over++;
  };
  num(a.prob, b.prob);
  for (const f of ['accuracy', 'fluency', 'prosodic', 'total']) { field = 'sentence ' + f; num((a.scores || {})[f], (b.scores || {})[f]); }
  num(a.nativeness, b.nativeness);
  if (a.words.length !== b.words.length) return {max: Infinity, over: 1, values, other: 1};
  a.words.forEach((w, k) => {
    const u = b.words[k];
    for (const f of ['prob', 'sounds_prob', 'present_prob', 'tone_prob', 'stress_prob', 'score', 'length_prob', 'start', 'end']) { field = 'word ' + f; num(w[f], u[f]); }
    if (w.omitted !== u.omitted) other++;
    w.syllables.forEach((s, j) => {
      for (const f of ['tone_prob', 'prob', 'stress_prob', 'start', 'end']) { field = 'syllable ' + f; num(s[f], u.syllables[j][f]); }
      if (s.tone_heard !== u.syllables[j].tone_heard) other++;
    });
    w.phones.forEach((p, j) => {
      const q = u.phones[j];
      for (const f of ['prob', 'p_lenient', 'p_strict', 'score', 'length_prob', 'start', 'end']) { field = 'sound ' + f; num(p[f], q[f]); }
      if (p.heard !== q.heard) other++;
    });
  });
  return {max, over, values, other, where};
}

function quantile(v, q) {
  const s = v.slice().sort((x, y) => x - y);
  return s[Math.round(q * (s.length - 1))];
}

// opts.threads: 0 = the single-thread module runs the speech model itself;
// N >= 1 = onnxruntime-web (opts.ort) runs it with N threads.
// opts.targets: a text server URL; clips with "text" instead of "target" get their target from it
// (as the page does for a typed sentence). opts.collect: an array that receives
// {id, lang, target, result} for every clip.
async function runSelfTest(Module, log, opts) {
  opts = opts || {};
  const threads = opts.threads || 0;
  const now = () => (IS_NODE ? Number(process.hrtime.bigint()) / 1e6 : performance.now());
  const manifest = JSON.parse(await readText(opts.manifest || (typeof process !== 'undefined' && process.env && process.env.MANIFEST) || 'tests/manifest.json'));
  const summary = [];
  for (const lang of Object.keys(manifest.clips)) {
    const modelBytes = await readBytes(manifest.model || 'models/model.onnx');
    const bundleBytes = await readBytes('models/pronunciada-' + lang + '.bin');
    let t = now();
    let scorer, session = null;
    try {
      if (threads) {
        opts.ort.env.wasm.numThreads = threads;
        session = await opts.ort.InferenceSession.create(modelBytes, {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
        scorer = createThreadedPronunciationScorer(Module, opts.ort, session, bundleBytes);
      } else {
        scorer = createPronunciationScorer(Module, modelBytes, bundleBytes);
      }
    } catch (e) {
      log(lang + ': FAILED to create the scorer: ' + e);
      summary.push({lang, failed: String(e)});
      continue;
    }
    const createMs = now() - t;
    const ms = [], stage = {model: [], align: [], score: []};
    let max = 0, over = 0, values = 0, other = 0, audio = 0, errors = 0, worst = '';
    let warm = true;
    for (const c of manifest.clips[lang]) {
      const wav = parseWave(await readBytes(c.wav));
      const target = c.text ? await requestTarget(opts.targets, c.text, lang) : await readText(c.target);
      const expected = c.expected ? JSON.parse(await readText(c.expected)) : null;
      if (warm) {
        await scorer.score(wav.samples, wav.rate, target, 0.5);  // warm-up, not timed
        warm = false;
      }
      t = now();
      const r = await scorer.score(wav.samples, wav.rate, target, 0.5);
      ms.push(now() - t);
      audio += wav.samples.length / wav.rate;
      if (r.error) {
        errors++;
        log(lang + ' ' + c.id + ': ' + r.error);
        continue;
      }
      if (opts.collect) opts.collect.push({id: c.id, lang, target, result: r});
      stage.model.push(r.timing_ms.model + r.timing_ms.adapter);
      stage.align.push(r.timing_ms.align);
      stage.score.push(r.timing_ms.score);
      if (!expected) continue;
      const d = compare(r, expected);
      if (d.max > max) worst = c.id + ': ' + d.where;
      max = Math.max(max, d.max);
      over += d.over;
      values += d.values;
      other += d.other;
    }
    let memory = null;
    if (IS_NODE) {
      memory = Math.round(process.memoryUsage().rss / 1048576);  // the whole process, threads' heaps included
    } else if (performance.measureUserAgentSpecificMemory) {
      try {
        memory = Math.round((await performance.measureUserAgentSpecificMemory()).bytes / 1048576);
      } catch (e) {
        memory = null;
      }
    }
    scorer.free();
    if (session) await session.release();
    const total = ms.reduce((x, y) => x + y, 0);
    const row = {
      lang, threads: threads || 'single-thread build', clips: ms.length, audio_s: +audio.toFixed(1), errors, values, max_diff: max, worst, over_tolerance: over,
      text_mismatches: other, create_scorer_ms: +createMs.toFixed(0),
      clip_ms: {median: +quantile(ms, 0.5).toFixed(0), p90: +quantile(ms, 0.9).toFixed(0), max: +quantile(ms, 1).toFixed(0)},
      median_ms: {features_and_model: +quantile(stage.model, 0.5).toFixed(0), alignment: +quantile(stage.align, 0.5).toFixed(1),
                  scoring: +quantile(stage.score, 0.5).toFixed(1)},
      times_real_time: +(audio * 1000 / total).toFixed(1),
      wasm_memory_mb: Math.round(Module.HEAPU8.buffer.byteLength / 1048576),
      page_memory_mb: memory,
    };
    summary.push(row);
    log(JSON.stringify(row));
  }
  return summary;
}

if (IS_NODE) {
  ({createPronunciationScorer: global.createPronunciationScorer,
    createThreadedPronunciationScorer: global.createThreadedPronunciationScorer,
    requestTarget: global.requestTarget} = require('./pronunciada.js'));
  const t0 = Number(process.hrtime.bigint()) / 1e6;
  const Module = require('./pronunciada-wasm-main.js');
  Module.onRuntimeInitialized = async () => {
    console.log(JSON.stringify({runtime_ready_ms: +(Number(process.hrtime.bigint()) / 1e6 - t0).toFixed(0)}));
    const threads = Number(process.env.THREADS || 0);
    let ort = null;
    if (threads) {
      ort = await import(require('path').resolve('ort/ort.wasm.min.mjs'));
      ort.env.wasm.wasmPaths = require('path').resolve('ort') + '/';
    }
    const s = await runSelfTest(Module, console.log, {threads, ort});
    process.exit(s.every((r) => !r.failed && r.errors === 0 && r.over_tolerance === 0 && r.text_mismatches === 0) ? 0 : 1);
  };
}
