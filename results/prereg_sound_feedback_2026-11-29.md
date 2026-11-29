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

## Parts 2 to 4. "What it sounded like", mouth-level hints, extra sounds

Written and committed before any recording of L2-ARCTIC, EpaDB or the speechocean762 test part was
scored with the new code. (While building the label reader, the annotation labels of four L2-ARCTIC
test recordings were printed to check that they line up with our sounds; no score was looked at.)

### What is tested

`result.sound_feedback()` (`pronunciada/sound_feedback.py`). For a sound that was replaced by
another one it gives

- **heard**: the sound of the language that fits best at that position when put into the reference
  in place of the expected one, with a confidence;
- **hint**: one articulatory feature that changed (voicing, place, manner, lateral, vowel height,
  backness, rounding, r-colouring, glide ...) and which way, with a confidence. The candidates are
  grouped by their value of the feature; the hint holds when changing the feature explains the audio
  better than keeping it, even if the model cannot tell which of several sounds it was.

Extra sounds (`pronunciada/extra_sounds.py`) are reported as their own items: a place between two
expected sounds, the best-fitting inserted sound and a confidence.

### What was fitted, and on what

- Both confidences: logistic regressions fitted on **speechocean762 train**, the 860 sounds whose
  expert annotation names the sound said instead (`bench/sound_feedback/fit_feedback.py`). Chosen
  by cross-validation over speakers on the same data. Cross-validated there: the exact sound is
  right 47 % of the time when always named; with confidence at least 0.8 it is named for 7 % of the
  substitutions and right 84 % of the time. The hint is right 78 % of the time when always given;
  with confidence at least 0.9 it is given for 40 % of the substitutions and right 93 % of the time.
- Extra sounds: slope and reporting bar per language on **FLEURS train** native recordings with
  planted cases (a sound taken out of the reference), `bench/sound_feedback/extra_fit.py`. The bar
  (confidence 0.5) is the evidence that 0.5 % of native gaps reach.
- The default bars of the `tier` field are 0.8 (hint) and 0.8 (heard), fixed here.
- Tried on speechocean762 train and dropped (reported in the write-up): re-ranking the candidates
  with the articulatory attribute heads, a prior on the distance between expected and heard sound,
  a softmax over the candidates as confidence, adding the contrast margin to the "which sound was
  off" score.

### Held-out data

L2-ARCTIC test (6 speakers, 900 recordings), EpaDB test (20 speakers, 1,263 recordings),
speechocean762 test (2,500 recordings). Evaluation only; no audio leaves the machine.

A *substitution* is an expected sound that the annotation says was replaced by a named sound which
maps to our symbols and differs from the expected one after the comparison folds (ʌ = ə, ɚ = ɝ,
ɒ = ɑ, dark l = l). Our sounds are aligned to the annotators' as in `bench/coach/eval_learners.py`.
Deletions, unclear sounds and sounds the annotation calls correct are not substitutions.

### Measures and pass rules

**Part 2, the exact sound.** Per corpus and pooled:

1. Share right when a sound is named for every substitution, next to the released method's
   candidate (`pronunciada.coach.heard_candidate`) and to what `result.coaching()` names at
   "balanced" (share named, share of those right).
2. Coverage and accuracy at confidence at least 0.9, 0.8, 0.7 and 0.5; and the largest coverage at
   which accuracy is at least 90 %, 80 %, 70 % when claims are taken in order of confidence.

Pass: (a) named for every substitution, the new evidence is right at least as often as the released
candidate in each corpus. (b) Pooled over the three corpora, claims with confidence at least 0.8 are
right at least 75 % of the time and claims with confidence at least 0.9 at least 85 % of the time
(a level counts only with 30 or more claims). If (b) fails, the confidence is reported as
optimistic and the documentation gives the measured accuracy instead of the nominal one. The
coverage is reported as measured, whatever it is; no minimum is set, because the practice data
already says it is small.

**Part 3, the hint.** A hint is right when the annotated sound differs from the expected one in the
claimed way: same direction for vowel height and backness, same value for place and manner, a
changed value for the two-valued features (`pronunciada.sound_evidence.claim_right`). Per corpus
and pooled: share right when always given; coverage and accuracy at confidence at least 0.9, 0.8,
0.7; the same restricted to substitutions whose exact sound has confidence below 0.8 (the cases the
hint is the fallback for). Next to it, the released feature claims of `result.coaching()` at
"balanced" (share of substitutions with a claim, share of first claims right).

Pass: pooled, hints with confidence at least 0.9 are right at least 85 % of the time and are given
for at least 25 % of the substitutions; hints with confidence at least 0.8 are right at least 75 %
of the time.

**The strict contrast score on real learners (reported, no pass rule).** For every annotated
substitution "expected E, said C": the share with `contrast(E, against=C)` below 0.5. For the same
(E, C) pairs, the share of sounds annotated as correct E that fall below 0.5 against C.

**Part 4, extra sounds (reported, no pass rule).**

- L2-ARCTIC test and EpaDB test mark added sounds. At the shipped bar: the share of annotated added
  sounds with an extra item at that gap or a neighbouring one; the share of our extra items that sit
  at or next to an annotated added sound; how often the named sound is the annotated one.
- speechocean762 test, whether to fold extras into the neighbouring sounds: the released coaching
  score per sound against the expert marks (sounds scored below 2; sounds in the experts'
  mispronunciation lists), area under the ROC curve and errors caught at the false-alarm rate of the
  "balanced" setting, (a) as released and (b) with the two sounds next to every reported extra
  raised to the top score. Extras stay separate items whichever is higher; this is a measurement of
  what folding costs or gains.
- Isolated short English words and carrier priming are examined on practice data only
  (FLEURS train); nothing is switched on.

**Nine other languages (reported, no pass rule).** No annotated learner substitutions exist for
them here. On the FLEURS test clips of part 1, one near sound per position is planted as the
expected sound: share of positions where the heard sound is the native sound and where the hint is
right. This is native speech and an upper bound, not a learner result.

### Stopping rule

One run of `python -m bench.sound_feedback.learner_eval` on the three held-out dumps at the commit
that adds this section. No refit, no change of bars or candidate sounds afterwards. Whatever fails
is reported as failing.

## Note added after the runs (29 November 2026)

Nothing above was changed. Two things differ in what was released, both decided after the results
were known and both described in [sound_feedback_2026-12.md](sound_feedback_2026-12.md):

- The extra-sound items were measured as written and then left out of the package. Their code is
  now `bench/sound_feedback/extra_sounds.py`, not `pronunciada/extra_sounds.py`.
- The default bar of the hint is 0.9, not 0.8, and a tier under its bar is not returned by default.
  The measurements above were made at the levels written down here and are reported at every
  level.
