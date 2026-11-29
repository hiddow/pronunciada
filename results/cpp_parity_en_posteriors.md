# C++ core against Python: en

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (10.2 minutes, 1300 words, 5542 sounds); model `model.q4.onnx`, bundle `pronunciada-en.bin` (9.00 MB).

Python side: `Scorer(lang, frontend=False, prosody=False, delivery=False), PRONUNCIADA_SENTENCE_HEAD=0`.

## Arithmetic check: PASS

The C++ tool reads Python's frame probabilities, so only the ported scoring code is compared. Tolerance 1e-07; largest difference 0.00e+00.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 18056 | | | 0 |
| "heard instead" | 5542 | | | 0 |

## End-to-end check: PASS

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 3.29e-07.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1300 | 1.07e-07 | 9.03e-10 | 0 |
| word: sounds | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1300 | 3.29e-07 | 1.31e-09 | 0 |
| sound probability | 5542 | 1.96e-10 | 8.72e-14 | 0 |
| sound: lenient | 5542 | 8.93e-11 | 3.40e-14 | 0 |
| sound: strict | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 18056 | | | 0 |
| "heard instead" | 5542 | | | 0 |

## How far this configuration is from the default product

Python against Python: the configuration above compared with `Scorer(lang, frontend=False)` and nothing switched off. "Over the tolerance" counts values that differ by more than 0.0001.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1300 | 6.16e-01 | 5.24e-03 | 527 |
| word: sounds | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 18056 | | | 0 |
| "heard instead" | 5542 | | | 0 |
