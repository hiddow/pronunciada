# Pre-registration: sound-level feedback (29 November 2026)

Each part below was written, and committed, before the held-out data of that part was scored with
the new code. Nothing in a part changes after its first held-out number is computed; the result is
published whatever it shows. Later parts are added to this file as their own sections, each with its
own commit, before their data is touched.

Everything here is an added layer. No existing output and no published benchmark number changes:
the probabilities of sounds, words and sentences do not read any of it.

## Part 1. Strict contrast score ("was it this sound or that one?")

### What is tested

`result.contrast(word_index, phone_index, against=X)` returns the probability that the expected
sound was said, given that the expected sound or X was said. It is computed from the acoustic
model's output and the reference only (`pronunciada/contrast.py`): the utterance is scored once with
the expected sound at that position and once with X there, everything else unchanged, and the
difference of the two log-likelihoods (the "margin") goes through one logistic curve per language.

### What was fitted, and on what

- The logistic curve (slope, bias) per language: FLEURS **train**, 400 native recordings per
  language, planted two-way cases (`bench/sound_feedback/contrast_fit.py`). Nothing else is fitted.
  No per-pair parameter, no threshold.
- Seen while developing (practice data, not a test): FLEURS **validation**, the contrast audit's 250
  clips per language and its swap list. On English validation the three weak directions were flagged
  99 %, 100 % and 100 % at 5 % native false alarms.

### Held-out data

FLEURS **test**: the contrast audit's own 250 held-out clips per language (226 for Korean) and its
seeded swap recipe (`bench/audit/contrast_audit.py --split test`; `bench/audit/contrasts.py`),
the same clips on which `results/tables/contrast_audit_test.json` was computed. Where a language's
word-to-sound rules have changed since the audit, the swap list is regenerated with the same seed
and the table says so.

A swap "said A, expected B" is scored as `contrast(expected = B, against = A)` on the native
recording, with the reference demanding B at that position and its alternatives cleared, as in the
audit. The native pool of a direction is every eligible native position that really expects B,
scored against A with its accepted alternatives kept (for the one-way contrasts, final devoicing and
Russian unstressed vowels: every native position of the expected symbols).

Italian doubling, Portuguese nasal vowels (both written as two sounds by the front-end) and Mandarin
tone are not two-sound contrasts and are not covered by this score. They are listed as not covered.

### Measures

For every direction:

1. **Hit at 5 % native false alarms** (the audit's operating point): the share of swaps whose
   contrast score is at or below the 5th percentile of that direction's native pool on the same
   split.
2. **The shipped rule, score < 0.5**: share of swaps flagged, and share of the native pool flagged.
3. Area under the ROC curve, and the audit's own figure for the shown sound probability next to it.

### Pass rule

- **English, primary.** Measure 1 is at least 85 % in each of the three directions the audit found
  weak or blind: tense vowel said for lax (53 % with the shown probability on validation), s said
  for θ (18 %), z said for ð (22 %).
- **English, the default threshold.** "Flag when the score is below 0.5" is documented as the
  default if, in each of the three directions, it flags at least 85 % of the swaps and at most 5 %
  of the native pool. If it does not, the default stays but the documentation gives the measured
  numbers per direction and says where a different threshold is needed.
- **The other nine languages.** The same table, every direction reported. A direction counts as
  passed by the same primary rule (measure 1 at least 85 %). Nothing is tuned to make a direction
  pass; a failing direction is reported as failing.

### What this test does not show

Swaps on native speech are clean examples of the other sound. A learner often produces something
between the two. How the score behaves on real learner speech is measured in part 2 (annotated
substitutions in L2-ARCTIC, EpaDB and speechocean762), with its own rule written before those
recordings are scored.

### Stopping rule

One run of `python -m bench.sound_feedback.contrast_eval --split test` at the commit that adds this
section's calibration file. No refit and no change of candidate sounds after it.
