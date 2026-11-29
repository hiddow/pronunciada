// A small JavaScript wrapper over the WebAssembly build of the scorer.
//
//   const scorer = createPronunciationScorer(Module, {bundle: './pronunciada-en.bin'});
//   const result = scorer.score(float32Samples, 16000, targetJsonText, 0.5);
//   scorer.free();
//
// `Module` is the Emscripten module of pronunciada-wasm-main.js, after its
// runtime has started (Module.onRuntimeInitialized).

function createPronunciationScorer(Module, options) {
  const opts = Object.assign({model: './model.onnx', bundle: './pronunciada-en.bin', numThreads: 1}, options || {});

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

  const handle = withString(opts.model, (m) => withString(opts.bundle, (b) => Module._PronunciadaWasmCreate(m, b, opts.numThreads)));
  if (!handle) {
    throw new Error('could not load ' + opts.model + ' and ' + opts.bundle);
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

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {createPronunciationScorer};
}
