# A 52 MB model with the full model's accuracy (29 November 2026)

Pronunciada 1.1.4 adds a third model file. `Scorer("en", precision="q4")` loads a 52 MB copy of the ZIPA
backbone that scores like the full 260 MB model on both held-out checks below, and better than the 71 MB
model shipped until now. It is slower than the 71 MB model and needs ONNX Runtime 1.23 or newer.

| | full model | 71 MB model (`int8`) | 52 MB model (`q4`) |
|---|---|---|---|
| File | 260 MB | 71 MB | 52.3 MB |
| Learner benchmark, overall score (six languages) | 0.830 | 0.827 | 0.831 |
| Rows significantly worse than the full model (of 68) | – | 6 | 1 |
| Against Azure, 84 comparisons: significant wins / significant losses | 55 / 0 | 52 / 1 | 55 / 0 |
| Ten-language gate, failing checks | – | 56 | 17 |
| Time for a 3.45-second English sentence, 4 threads / 1 thread | 54 / 105 ms | 44 / 70 ms | 59 / 125 ms |
| Peak memory, one English sentence | 501 MB | 323 MB | 293 MB |

All numbers are in [tables/small_model_2026-11-29.json](tables/small_model_2026-11-29.json).

## What the file is

ZIPA's `model.onnx` with the weights of its matrix multiplications stored in 4 or 8 bits instead of 32
(the ONNX Runtime operator `MatMulNBits`). Which layer gets which setting was decided layer by layer.
The other weights are stored as 16-bit floats and six identical tables were merged into one. The
arithmetic is unchanged: the model still computes in 32-bit floats. That is the difference from the
71 MB file, which also computes in 8-bit integers; it is why this file keeps the accuracy and why it is
not faster.

The 4-bit weights are not simply rounded. Each layer is quantised with GPTQ (Frantar et al., 2022),
which rounds one row of weights at a time and spreads the rounding error over the rows not yet rounded,
using statistics of the layer's inputs. With every layer at 4 bits, plain rounding moved the model's
output three times as far as GPTQ did. A planner then spends a size budget where it buys the most:
layers that hurt at 4 bits stay at 8.

Everything was tuned on practice clips only (FLEURS train, 12 recordings per language for the
statistics, 200 for comparing layouts). `bench/opt/wquant.py` has the code and the tuning record;
`bench/opt/wq_recipes/wq-u52.json` is the layout. `python bench/opt/wquant.py build wq-u52` rebuilds the
file byte for byte (SHA-1 `0497284dc8151ede36a21c6d361497c52ffec1f0`).

## How it was tested

The rules for passing were written down before each result was looked at.

**Learner benchmark.** The benchmark of [learner_benchmark.md](learner_benchmark.md) with the build in
place of the full model, 17,047 recordings (L3HK left out, its audio was not on the test machine),
every row paired against the full model. Rule: the overall score is not significantly below the full
model's and at least the 71 MB model's, and no more rows are significantly worse than for the 71 MB
model.

**Ten-language gate.** The whole Azure scoreboard suite (`bench.opt.gate`, 416 rows, 356 with a paired
test) against a fresh run of the full model at the same commit, which reproduced the published tally of
55 significant wins and no significant loss. Rule: no comparison with Azure becomes a significant loss,
and fewer checks fail than for the 71 MB model on the same gate.

| build | file | learner benchmark overall (p against full) | rows worse / better (of 68) | gate: failing checks | Azure tally¹ |
|---|---|---|---|---|---|
| full model | 260 MB | 0.830 | – | – | 55 / 17 / 1 / 11 / 0 |
| 71 MB model | 71 MB | 0.827 (0.26) | 6 / 0 | 56 | 52 / 18 / 2 / 11 / 1 |
| **wq-u52 (released as `q4`)** | 52.3 MB | 0.831 (0.78) | 1 / 2 | 17 | 55 / 18 / 0 / 11 / 0 |
| wq-s55 | 53.4 MB | 0.833 (0.19) | 4 / 2 | 22 | 54 / 18 / 1 / 10 / 1 |
| wq-s50 | 48.6 MB | 0.831 (0.53) | 1 / 4 | 17 | 55 / 17 / 0 / 10 / 2 |
| wq-s45 | 43.5 MB | 0.834 (0.15) | 0 / 4 | 18 | 55 / 17 / 1 / 9 / 2 |

¹ significantly ahead / ahead / level / behind / significantly behind.

wq-u52 is the layout the practice clips chose, and the only build that passed both rules. On the gate,
5 of its 356 paired rows differ from the full model with p < 0.05, where chance alone gives 18. For the
71 MB model it is 26, of which 16 are worse.

## What to know before relying on it

- **The smaller builds are not shown to be worse.** They match the full model on the learner benchmark
  too. They are not released because one or two comparisons with Azure tip into significant losses.
  Those are two rows where the full model itself sits at p = 0.054, just above the 0.05 line: Mandarin
  tone swaps, right word blamed (0.300, Azure 0.387) and Japanese native false alarms (2.8 %, Azure
  2.0 %). One item out of 150, or a different set of clips at the same rate, is enough to cross it. So
  the differences between the four builds on the gate are within the noise of such rows.
- **The same two rows are why "no significant loss against Azure" is a narrow statement** for the full
  model on those two comparisons.
- **Small costs that show up in every build:** changed-word detection on real Common Voice recordings
  (test A) is 0.002 to 0.007 lower in several languages (for wq-u52: English −0.0034, German −0.0035,
  Russian −0.0047; none significant on its own), and Mandarin "right word blamed" on far-changed words
  is 0.873 where the full model has 0.900 (p 0.034).
- **Speed.** About 10 % slower than the full model with four threads and 20 % with one; the 71 MB model
  stays the fastest. Timing: whole scorer, English, one 3.45-second speechocean762 sentence, fresh audio
  on every run, median of 30, Apple M3 Pro.
- **ONNX Runtime 1.23 or newer.** 1.18 to 1.21 refuse to load the file and 1.22 fails on its first run;
  1.23.0, 1.23.2, 1.24.4, 1.26.0, 1.28.0, 1.30.0 and 1.32.0 give the same output to the last digit.
  Pronunciada says so when the installed version is too old.
- **Not tested:** phones, the browser runtime, or the runtime bundled with sherpa-onnx.

## License

The file is a modified copy of [anyspeech/zipa-small-crctc-500k](https://huggingface.co/anyspeech/zipa-small-crctc-500k)
(Zhu et al., "ZIPA: A family of efficient models for multilingual phone recognition", ACL 2025), which
is licensed CC BY 4.0. The modified file carries the same license and is hosted at
[huggingface.co/kimitonatsu/pronunciada](https://huggingface.co/kimitonatsu/pronunciada/tree/main/zipa-small-crctc-500k),
with the changes described next to it.
