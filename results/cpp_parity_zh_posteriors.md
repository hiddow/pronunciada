# C++ core against Python: zh

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (10.6 minutes, 1121 words, 4975 sounds); model `model.q4.onnx`, bundle `pronunciada-zh.bin` (3.23 MB).

Python side: `Scorer(lang, frontend=False, prosody=False, delivery=False), PRONUNCIADA_SENTENCE_HEAD=0`.

## Arithmetic check: PASS

The C++ tool reads Python's frame probabilities, so only the ported scoring code is compared. Tolerance 1e-07; largest difference 2.44e-08.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1121 | 1.11e-16 | 2.97e-19 | 0 |
| word: sounds | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 4975 | 2.44e-08 | 4.91e-12 | 0 |
| sound: lenient | 4975 | 2.44e-08 | 4.91e-12 | 0 |
| sound: strict | 4975 | 2.44e-08 | 4.91e-12 | 0 |
| timestamps | 16312 | | | 0 |
| "heard instead" | 4975 | | | 0 |

## End-to-end check: PASS

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 6.62e-05.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1121 | 3.36e-07 | 1.97e-09 | 0 |
| word: sounds | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1121 | 1.63e-07 | 1.63e-09 | 0 |
| sound probability | 4975 | 6.62e-05 | 1.41e-08 | 0 |
| sound: lenient | 4975 | 4.60e-05 | 1.01e-08 | 0 |
| sound: strict | 4975 | 7.45e-07 | 7.77e-10 | 0 |
| timestamps | 16312 | | | 0 |
| "heard instead" | 4975 | | | 0 |

## How far this configuration is from the default product

Python against Python: the configuration above compared with `Scorer(lang, frontend=False)` and nothing switched off. "Over the tolerance" counts values that differ by more than 0.0001.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1121 | 6.18e-01 | 1.90e-02 | 1104 |
| word: sounds | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 4975 | 8.34e-01 | 4.50e-03 | 886 |
| sound: lenient | 4975 | 9.07e-01 | 4.42e-03 | 885 |
| sound: strict | 4975 | 6.74e-01 | 2.41e-03 | 316 |
| timestamps | 16312 | | | 0 |
| "heard instead" | 4975 | | | 6 |
