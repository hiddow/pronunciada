// A small JavaScript wrapper over the WebAssembly build of the scorer.
//
//   const scorer = createPronunciationScorer(Module, modelBytes, bundleBytes);
//   const result = scorer.score(float32Samples, 16000, targetJsonText, 0.5);
//   scorer.free();
//
// `Module` is the Emscripten module of pronunciada-wasm-main.js, after its
// runtime has started (Module.onRuntimeInitialized). modelBytes and
// bundleBytes: Uint8Array of model.onnx and pronunciada-<lang>.bin.
//
// The threaded variant runs the speech model in onnxruntime-web, which can
// use several threads when the page is cross-origin isolated; the rest of the
// scoring runs in this module, as in the single-thread variant:
//
//   const session = await ort.InferenceSession.create(modelBytes, {executionProviders: ['wasm']});
//   const scorer = createThreadedPronunciationScorer(Module, ort, session, bundleBytes);
//   const result = await scorer.score(float32Samples, 16000, targetJsonText, 0.5);

function createPronunciationScorer(Module, modelBytes, bundleBytes, numThreads) {
  function withString(text, fn) {
    const n = Module.lengthBytesUTF8(text) + 1;
    const p = Module._malloc(n);
    Module.stringToUTF8(text, p, n);
    try {
      return fn(p);
    } finally {
      Module._free(p);
    }
  }

  function copyIn(bytes) {
    const p = Module._malloc(bytes.length);
    if (!p) throw new Error('out of memory');
    Module.HEAPU8.set(bytes, p);
    return p;
  }

  const pm = copyIn(modelBytes);
  const pb = copyIn(bundleBytes);
  let handle;
  try {
    handle = Module._PronunciadaWasmCreateFromBuffers(pm, modelBytes.length, pb, bundleBytes.length, numThreads || 1);
  } finally {
    Module._free(pm);
    Module._free(pb);
  }
  if (!handle) {
    throw new Error('could not load the model and the language file');
  }

  return {
    language: Module.UTF8ToString(Module._PronunciadaWasmLanguage(handle)),

    // samples: Float32Array, mono, in [-1, 1]; sampleRate must be 16000.
    // target: the "pronunciada-target" object or its JSON text.
    // Returns the result object ({prob, words: [{text, prob, phones: [...]}], ...})
    // or {error: "..."}.
    score(samples, sampleRate, target, strictness) {
      const text = typeof target === 'string' ? target : JSON.stringify(target);
      const p = Module._malloc(samples.length * 4);
      Module.HEAPF32.set(samples, p / 4);
      try {
        const out = withString(text, (t) => Module._PronunciadaWasmScore(handle, p, samples.length, sampleRate, t, strictness === undefined ? 0.5 : strictness));
        const json = Module.UTF8ToString(out);
        Module._free(out);
        return JSON.parse(json);
      } finally {
        Module._free(p);
      }
    },

    free() {
      Module._PronunciadaWasmDestroy(handle);
    },
  };
}

function createThreadedPronunciationScorer(Module, ort, session, bundleBytes) {
  function withString(text, fn) {
    const n = Module.lengthBytesUTF8(text) + 1;
    const p = Module._malloc(n);
    Module.stringToUTF8(text, p, n);
    try {
      return fn(p);
    } finally {
      Module._free(p);
    }
  }
  function takeString(p) {
    const s = Module.UTF8ToString(p);
    Module._free(p);
    return s;
  }

  const pb = Module._malloc(bundleBytes.length);
  if (!pb) throw new Error('out of memory');
  Module.HEAPU8.set(bundleBytes, pb);
  let handle;
  try {
    handle = Module._PronunciadaWasmCreateExternal(pb, bundleBytes.length);
  } finally {
    Module._free(pb);
  }
  if (!handle) throw new Error('could not load the language file');

  // one output tensor into the module: rows of the last dimension
  function setOutput(k, name, tensor, frames) {
    const dim = tensor.dims[tensor.dims.length - 1];
    const data = tensor.data;
    const p = Module._malloc(frames * dim * 4);
    Module.HEAPF32.set(data.subarray(0, frames * dim), p / 4);
    try {
      withString(name, (pn) => Module._PronunciadaWasmSetOutput(handle, k, pn, p, frames, dim));
    } finally {
      Module._free(p);
    }
  }

  return {
    language: Module.UTF8ToString(Module._PronunciadaWasmExternalLanguage(handle)),
    threaded: true,

    // as score() of createPronunciationScorer, but returns a Promise
    async score(samples, sampleRate, target, strictness) {
      const text = typeof target === 'string' ? target : JSON.stringify(target);
      const ps = Module._malloc(samples.length * 4);
      Module.HEAPF32.set(samples, ps / 4);
      let runs;
      try {
        runs = withString(text, (t) => Module._PronunciadaWasmPrepare(handle, ps, samples.length, sampleRate, t));
      } finally {
        Module._free(ps);
      }
      if (runs < 0) return {error: Module.UTF8ToString(Module._PronunciadaWasmExternalError(handle))};
      const layers = takeString(Module._PronunciadaWasmOutputNames(handle)).split('\n').filter((x) => x);
      const fetches = ['log_probs', 'log_probs_len', ...layers];
      const t0 = performance.now();
      for (let k = 0; k < runs; k++) {
        const T = Module._PronunciadaWasmRunFrames(handle, k);
        const pf = Module._PronunciadaWasmRunFeatures(handle, k);
        const x = new Float32Array(Module.HEAPF32.buffer, pf, T * 80).slice();
        const out = await session.run({
          x: new ort.Tensor('float32', x, [1, T, 80]),
          x_lens: new ort.Tensor('int64', BigInt64Array.from([BigInt(T)]), [1]),
        }, fetches);
        const frames = Number(out.log_probs_len.data[0]);
        setOutput(k, 'log_probs', out.log_probs, frames);
        for (const name of layers) setOutput(k, name, out[name], frames);
        for (const name of fetches) out[name].dispose && out[name].dispose();
      }
      const msModel = performance.now() - t0;
      const r = JSON.parse(takeString(Module._PronunciadaWasmFinish(handle, strictness === undefined ? 0.5 : strictness)));
      if (r.timing_ms) r.timing_ms.model = msModel;
      return r;
    },

    free() {
      Module._PronunciadaWasmDestroyExternal(handle);
    },
  };
}

// The target of a typed sentence from a text server (scripts/text_targets_server.py): POST
// {text, lang}, JSON back in the format of pronunciada.core.phones_for. Only the text is sent.
// Throws an Error whose `kind` is 'network' (not reachable), 'rejected' (the server refused the
// text; `message` is its reason), 'timeout' or 'server'. onSlow() is called once if no answer
// has come after slowMs.
async function requestTarget(url, text, lang, {onSlow, slowMs = 1500, timeoutMs = 30000} = {}) {
  const fail = (kind, message) => Object.assign(new Error(message), {kind});
  const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const slow = onSlow ? setTimeout(onSlow, slowMs) : null;
  const stop = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
  let resp;
  try {
    resp = await fetch(url, {
      method: 'POST', mode: 'cors', credentials: 'omit',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, lang}),
      signal: ctrl ? ctrl.signal : undefined,
    });
  } catch (e) {
    throw e && e.name === 'AbortError' ? fail('timeout', 'no answer from the server') : fail('network', 'the server could not be reached');
  } finally {
    if (slow) clearTimeout(slow);
    if (stop) clearTimeout(stop);
  }
  let body = null;
  try {
    body = await resp.json();
  } catch (e) {
    body = null;
  }
  if (resp.status >= 400 && resp.status < 500) throw fail('rejected', (body && body.error) || 'the server did not accept the text');
  if (!resp.ok || !body || !Array.isArray(body.words)) throw fail('server', (body && body.error) || 'the server failed');
  return body;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {createPronunciationScorer, createThreadedPronunciationScorer, requestTarget};
}
