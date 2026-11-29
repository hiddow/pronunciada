# Sound-level feedback: what is reliable and what is not (December 2026)

**In one paragraph.** Pronunciada can now answer "was it this sound or that one?" sharply, and it
gives sound-level feedback in three tiers, each with a confidence that held up on recordings it had
never seen. What it cannot do is name the exact sound a real learner said most of the time: the
best guess agrees with the annotator about half the time, and only one substitution in twenty-five
gets a guess sure enough to show as fact. The mouth-level hint (too open, not voiced, tongue too far
back) is the more dependable statement, as planned, but it too can be given with high confidence
far less often on finely annotated learner speech than on the practice data. Nothing that existed
before changes: no probability, no word or sentence score, no `coaching()` item, no published
benchmark number.

The rules for passing were written and committed before each held-out set was scored
([prereg_sound_feedback_2026-11-29.md](prereg_sound_feedback_2026-11-29.md)). Where a rule failed,
it says so below. How to use the new calls: [docs/COACHING.md](../docs/COACHING.md), section 0.

## What ships in 1.1.6, and what does not

Decided by the owner after reading these results, with one rule: a feature that can rarely speak
but is right when it does may ship, because it stays silent otherwise; a feature that is often
wrong may not.

| piece | in the package? | why |
|---|---|---|
| `result.contrast()` | **yes**, stable | passed its held-out check |
| the exact sound heard, with its confidence | **yes**, given only at confidence 0.8 or more | right 94 % of the time at that level; silent for 96 % of substitutions |
| the mouth-level hint, with its confidence | **yes**, given only at confidence 0.9 or more | right 94 % of the time at that level; silent for 91 % of substitutions |
| extra-sound items | **no** | 22 % of real added sounds found (part 4). Measured and left out; the code is under `bench/sound_feedback/`, the numbers stay here |
| native carrier speech before a lone English word | **no** | one experiment on practice data (part 1); stays an experiment |

`sound_feedback()` is marked new and subject to change. Everything that failed is kept below.

## Results at a glance

| part | question | result |
|---|---|---|
| 1 | Does a strict two-way score catch the swaps the shown probability lets through? | **Passed.** English, the three weak directions: 96 %, 100 %, 100 % caught at 5 % native false alarms. Ten languages: 108 of 119 directions pass. |
| 1 | Does it catch what phoneticians mark in real learner speech? | **Mostly not** (no rule set): 79 % on speechocean762, 20 % on L2-ARCTIC, 25 % on EpaDB. |
| 2 | Is the named sound right, and is its confidence honest? | **Passed.** Right 52 % when always named (released method 46 %). With confidence at least 0.8: right 94 %, but given for 4 % of substitutions. |
| 3 | Is the mouth-level hint right, with an honest confidence, often enough? | **Accuracy passed, coverage failed.** At confidence 0.9: right 94 %; given for 9 % of substitutions against the 25 % written down beforehand. |
| 4 | Extra sounds as their own items; fold them into neighbours? | Folding costs accuracy on speechocean762 (AUC 0.820 to 0.807). On real learners the items are weak: 22 % of annotated extra sounds found. **Left out of the package.** |
| 4 | Lone words; carrier priming | The contrast score keeps working on lone words (93 % at 6.9 % false alarms); native speech played first improves it (96 % at 3.9 %). Practice data only, not switched on. |

## What was added

- `result.contrast(word_index, phone_index, against=None)`: the probability that the expected sound
  was said, given that it or the competitor was (`pronunciada/contrast.py`).
- `result.sound_feedback(sensitivity="balanced", strict=False, sounds=None, bars=None)`: per
  reported sound, tier 1 `off`, tier 2 `hint`, tier 3 `heard`, the strict evidence `contrast`, the
  strongest tier given and a default sentence (`pronunciada/sound_feedback.py`,
  `sound_evidence.py`). `hint` and `heard` are `None` unless their confidence reaches the bar
  (default 0.9 and 0.8); `bars={"hint": 0.0, "heard": 0.0}` returns everything.
- Five tip sentences for hints (`pronunciada/tips.py`, `hint_tip`).
- Two small data files: `pronunciada/data/coach/contrast.json` (four numbers per language) and
  `sound_feedback.json` (two logistic regressions).
- Not in the package: the extra-sound evidence (`bench/sound_feedback/extra_sounds.py`, bars in
  `results/tables/sound_feedback_extra_bars.json`) and the carrier experiment
  (`bench/sound_feedback/isolated_words.py`).

How it works, in short. For one position of the reference, the recording is scored again with each
sound of the language put there instead of the expected one, everything else unchanged, summing
over all alignments exactly as the scorer's own evidence does. This uses one forward and one
backward pass over the reference and is exact (checked against building every variant separately,
to 1e-14 on real recordings). The difference between two of those log-likelihoods is the contrast
margin; the best other sound is the "heard" candidate; grouping the candidates by a feature gives
the hint; inserting a sound between two positions gives the extra-sound evidence.

Cost, measured on 120 speechocean762 sentences (15 sounds on average, 4 threads, scoring itself
65 ms): the first `contrast()` call builds the table in 7 ms (95th percentile 12 ms);
`sound_feedback()` then takes 1.4 ms (95th percentile 2.2 ms). The extra-sound evidence, which is
not in the package, cost 13 ms more. The result's JSON and its `coaching()` items were identical
before and after the calls on all 120 (checked again on the trimmed code).

## Part 1. Strict contrast score

**Fitted:** one slope and one bias per language on FLEURS train (400 native recordings per
language, planted two-way cases). The slopes are 0.75 to 1.02 and the biases within 0.15 of zero:
the raw margin was nearly a calibrated log-odds already. No per-pair number, no threshold.

**Held-out test:** the contrast audit's own FLEURS test clips and seeded swap recipe. A swap "said
A, expected B" is a native recording whose reference demands B where the speaker said A. The native
pool of a direction is every native position that really expects B.

English (250 recordings). "Shown probability" is the released `PhoneResult.prob` at the threshold
that flags 5 % of all native sounds, from the audit's own test table.

| said / expected | shown probability, caught at 5 % native false alarms | contrast score, caught at 5 % native false alarms | `prob < 0.5`: caught | native sounds flagged |
|---|---|---|---|---|
| **tense vowel for lax** (i for ɪ, u for ʊ) | 50 % | **96 %** | 94 % | 2.1 % |
| **s for θ** | 99 % | **100 %** | 99 % | 1.7 % |
| **z for ð** | 98 % | **100 %** | 100 % | 0.8 % |
| lax vowel for tense | 93 % | 99 % | 99 % | 3.8 % |
| voiced for voiceless | 80 % | 100 % | 98 % | 2.4 % |
| voiceless for voiced | 75 % | 99 % | 97 % | 3.5 % |
| ŋ for n (word-final) | 76 % | 100 % | 99 % | 0.6 % |
| ð for d | 85 % | 100 % | 98 % | 0.9 % |
| the other 16 directions | 89 % to 100 % | 98 % to 100 % | 95 % to 100 % | 0.0 % to 3.4 % |

Both rules passed: at least 85 % in each of the three directions at 5 % native false alarms, and
the plain rule `prob < 0.5` flags at least 85 % of the swaps and at most 5 % of natives in each.

**A correction to what this work started from.** The task quoted the audit's English rows "s for θ
18 %, z for ð 22 %". Those are from the audit's first run on validation data, before the caps of
round 16. On the audit's test split the released probability already catches them (99 % and
98 %). Of the three, only "tense vowel for lax" was still weak in the release (50 %).

**Ten languages.** 108 of 119 directions reach 85 %. Averaged over the directions the contrast
score catches 96 % at 5 % native false alarms, the shown probability 83 %; it is higher in 93
directions and lower in 10. The 11 that do not pass:

| language: said / expected | contrast score | shown probability | why |
|---|---|---|---|
| German: final sound devoiced, voiced expected | 36 % | 43 % | natives devoice; not a learner error |
| German: long vowel for short / short for long | 67 % / 79 % | 39 % / 57 % | length is weak in the model's output |
| Italian: close mid vowel for open / open for close | 84 % / 77 % | 91 % / 28 % | regional variation among natives |
| Portuguese: close mid vowel for open | 83 % | 79 % | the same |
| Portuguese: s for ʃ | 62 % | 99 % | 76 native positions; natives vary (26 % flagged) |
| Russian: final devoicing / unstressed vowel read as written | 81 % / 83 % | 81 % / 58 % | |
| Korean: aspirated for plain / plain for aspirated | 53 % / 79 % | 83 % / 98 % | the released head-based evidence (COACHING.md 3e) is better here |

Japanese vowel length and っ, which the audit called blind, come out at 88 % to 92 % at 5 % native
false alarms, because the two-way question "is the length mark there or not" is sharper than the
general evidence. But with the plain rule `prob < 0.5` the two directions are lopsided (long
expected: 32 % to 49 % of native long sounds are flagged), so a Japanese app needs its own
threshold; the length channel of round 15 remains the tool for length.
Italian doubling, Portuguese nasal vowels and Mandarin tone are not two-sound contrasts and are not
covered. All 119 rows are in the appendix and in
[tables/sound_feedback_contrast_test.json](tables/sound_feedback_contrast_test.json).

**On real learners (reported, no rule was set).** For every substitution "expected E, said C" that
the annotators wrote down, `contrast(E, against=C)` was computed, and the same for sounds they
called correct, for the same pairs.

| | substitutions | flagged (`prob < 0.5`) | correct sounds flagged, same pairs |
|---|---|---|---|
| speechocean762 test (experts list the clear replacements) | 558 | 79 % | 6.2 % |
| L2-ARCTIC test (phoneticians mark every deviation) | 2,892 | 20 % | 2.4 % |
| EpaDB test (the same) | 2,926 | 25 % | 5.9 % |

The most frequent L2-ARCTIC substitutions show why: d for ð (437 cases) 3 % flagged, s for z (408)
7 %, i for ɪ (157) 4 %. To the speech model these learners' sounds are still closer to the expected
sound than to the one the phonetician wrote; a dental stop for /ð/ and a weakly voiced final /z/
are also common in native speech. The contrast score answers "which of the two was this closer
to", cleanly. It does not reproduce a phonetician's marks. A benchmark made of scripted errors
read by synthetic voices is like the planted swaps, not like these.

**Lone words (practice data, FLEURS train).** 500 words of 2 to 6 sounds cut out of native
sentences at the aligned word boundaries, 2,348 contrast positions.

| | swaps flagged (`prob < 0.5`) | native sounds flagged | caught at 5 % native false alarms |
|---|---|---|---|
| contrast score, same positions inside the sentence | 98.6 % | 1.4 % | 99.7 % |
| contrast score, lone word | 93 % | 6.9 % | 91 % |
| contrast score, lone word after native carrier speech | 96 % | 3.9 % | 97 % |
| shown probability, lone word | 29 % (below 0.5) | 3.1 % | 33 % |
| shown probability, lone word after carrier speech | 26 % (below 0.5) | 1.2 % | 53 % |

On lone words the released probability flags about a third of the planted swaps, which matches
what the outside developer saw; the contrast score flags 93 %. The weak spots on lone words are
vowels: "ɪ said, i expected" 78 % caught with 22 % native false alarms, æ / ɛ 85 % to 89 % with 12 %
to 15 %. The carrier (the first 1.4 to 1.7 s of six FLEURS train recordings that are not among the
500 words' recordings, the French recipe) repairs most of that: 94 % with 5.5 %, and 89 % to 97 %
with 3 % to 9 %. This is one experiment on practice data with words cut from sentences, not words
said alone, so it is reported and not switched on. It is the obvious next thing to test on real
single-word recordings.

## Part 2. "What it sounded like"

**Fitted:** a logistic regression on speechocean762 train (the 860 substitutions whose annotation
names the sound said), chosen by cross-validation over speakers. Inputs: how much better the best
other sound fits than the expected one, how much better than the runner-up, vowel or consonant,
and whether two cruder readings (the span's average posterior, the greedy decode) name the same
sound.

**Held-out:** speechocean762 test (571 substitutions, 72 speakers), L2-ARCTIC test (2,937, 6
speakers), EpaDB test (2,990, 20 speakers).

| | right when always named | released candidate | difference (speaker bootstrap) | `coaching()` today: names a sound for / right |
|---|---|---|---|---|
| speechocean762 test | 42 % | 36 % | +6.8 points, p = 0.003 | 9 % / 69 % |
| L2-ARCTIC test | 53 % | 48 % | +5.2, p < 0.001 | 2 % / 75 % |
| EpaDB test | 53 % | 46 % | +7.0, p < 0.001 | 2 % / 76 % |

Consonants are named right 56 % to 64 % of the time, vowels 36 % to 44 %.

Accuracy against coverage, pooled over the three sets (6,498 substitutions):

| confidence at least | named for | right | pass rule |
|---|---|---|---|
| 0.9 | 0.5 % (31) | 97 % | at least 85 %: passed |
| 0.8 | 4.1 % (264) | 94 % | at least 75 %: passed |
| 0.7 | 8.5 % (550) | 86 % | |
| 0.5 | 26 % (1,670) | 77 % | |
| always | 100 % | 52 % | |

Taking the claims in order of confidence, the largest share of substitutions that can be named
while staying at least 90 % right is 6 % (speechocean762 7.5 %, L2-ARCTIC 6.0 %, EpaDB 6.7 %); at
least 80 % right, 12 %; at least 70 %, 32 %. The confidence is on the cautious side on all three
sets. So a caller can ask for "only when at least 90 % right" and get it, for about one
substitution in sixteen.

## Part 3. Mouth-level hints

**Fitted:** a logistic regression on the same 860 substitutions, one row per feature claim: the
feature's margin, which feature it is (own intercept and slope) and the two sound-level margins.
The hint is the claim with the highest confidence.

A hint is right when the annotated sound differs from the expected one in the claimed way: same
direction for vowel height and backness, same value for place and manner, a changed value for the
two-valued features.

| | right when always given | confidence ≥ 0.9: given for / right | ≥ 0.8 | ≥ 0.7 | `coaching()` feature claims today: given for / right |
|---|---|---|---|---|---|
| speechocean762 test | 80 % | 42 % / 93 % | 65 % / 91 % | 77 % / 88 % | 14 % / 81 % |
| L2-ARCTIC test | 66 % | 6.1 % / 92 % | 13 % / 91 % | 21 % / 85 % | 1.9 % / 77 % |
| EpaDB test | 56 % | 6.5 % / 97 % | 17 % / 84 % | 26 % / 81 % | 0.6 % / 79 % |
| **pooled** | **62 %** | **9.4 % / 94 %** | **20 % / 88 %** | 28 % / 84 % | |

Pass rules, pooled: right at least 85 % at confidence 0.9: **passed** (94 %). Right at least 75 % at
0.8: **passed** (88 %). Given for at least 25 % of substitutions at confidence 0.9: **failed**
(9.4 %). The 25 % came from the practice data (40 % there) and holds on speechocean762 test (42 %),
which has the same kind of speakers and annotation. On the two sets where phoneticians marked every
deviation the model more often sides with the expected sound, and then no hint can be confident.

**Default bar.** The run above was made with both default bars at 0.8. After it, the owner set the
hint's default bar to 0.9, the level at which the hint was right 94 % of the time pooled and at
least 92 % in every corpus (at 0.8: 88 % pooled, 84 % on EpaDB). The accuracy at 0.9 is one of the
figures written down beforehand; choosing it as the default is a decision taken with the test
results in hand. The exact sound keeps 0.8 (94 % in each corpus).

Where the exact sound is not reliable (its confidence below 0.8: 96 % of all substitutions), the
hint is right 79 % (speechocean762), 64 % (L2-ARCTIC) and 55 % (EpaDB) of the time when always
given, and at confidence 0.9 it is right 93 %, 90 % and 97 % for 40 %, 4.8 % and 5.7 % of them.
Where the exact sound is wrong, the hint is still right 68 %, 38 % and 26 % of the time.

Which features are dependable differs by corpus. Height direction: 91 % right on speechocean762,
50 % to 59 % on the other two when always given. Voicing: 75 % to 85 % everywhere. Glide, rounding
and (on EpaDB) r-colour are poor when always given; the confidence keeps them out of the 0.9 set.

## What an app would actually show (added after the run, descriptive)

Both tier confidences assume that the sound was replaced. Whether it was is tier 1. On L2-ARCTIC
and EpaDB every sound is annotated, so the statements the bars let through can be checked end to
end; a statement about a sound the annotator calls correct counts as wrong. (speechocean762 cannot
be used for this: it names the replacing sound only for its worst sounds.)

Of the annotated substitutions, 18 % are reported at all at "balanced" in both corpora, and of the
reported sounds the annotators call 42 % (L2-ARCTIC) and 27 % (EpaDB) correct.

| "balanced" | L2-ARCTIC test | EpaDB test |
|---|---|---|
| exact sound given (confidence ≥ 0.8): share of reported / agrees with the annotator | 7 % / 64 % | 9 % / 89 % |
| **hint given at the released bar 0.9**: share / the annotated sound differs that way | 13 % / 46 % | 15 % / 66 % |
| hint given at 0.8 (the first run's bar) | 24 % / 38 % | 31 % / 56 % |
| nothing but "this sound was off" (released bars): share / annotator also marks the sound | 80 % / 57 % | 76 % / 71 % |

With "careful" fewer sounds are reported (8 % and 7 % of the substitutions) and a hint at the
released bar agrees 52 % and 66 % of the time (43 % and 54 % at 0.8). Multiplying the tier-1
confidence by the hint's confidence orders the hints better than the hint's confidence alone (among
sounds reported at "eager", at 0.8: 50 % and 64 % right against 38 % and 53 %) but is not a
calibrated probability
([tables/sound_feedback_joint_confidence.json](tables/sound_feedback_joint_confidence.json)).

Plainly: a confident hint is right 94 % of the time about a sound that really was replaced. When
the system says a sound was off and gives a hint, a phonetician agrees with the hint about half to
two thirds of the time, mainly because in a quarter to four tenths of those cases the phonetician
found nothing wrong with the sound. The hint is "right when it speaks" in the first sense, not in
the second; hints should be worded as suggestions.

## Part 4. Extra sounds (measured, left out of the 1.1.6 package)

Extra-sound items were built and measured as planned, and are not released: on real learner
speech they find 22 % of the annotated added sounds, which is too often wrong or silent to put in
front of a learner. The code is kept under `bench/sound_feedback/extra_sounds.py` and the bars in
`results/tables/sound_feedback_extra_bars.json` so that the numbers below can be reproduced.

**Evidence:** for every gap between two expected sounds (and before the first, after the last),
the recording is scored with one more sound inserted there, for every sound of the language.
**Fitted:** per language on FLEURS train (150 native recordings): the reporting bar is the evidence
that 0.5 % of native gaps reach. On natives whose text had one sound taken out, the bar finds 66 %
(Russian) to 91 % (French) of the planted extras and names the sound right 87 % to 99 % of the time
(table in the appendix).

**On real learners.** L2-ARCTIC test marks 232 added sounds (the most common: a schwa, 92 times).
At the bar, 22 % of them have an extra item at that gap or a neighbouring one; of the 133 items
reported, 36 % sit at or next to an annotated one; when found, the named sound is the annotated one
56 % of the time. That is weak. The margin an added sound can earn is small, because the model
spends about one frame on a sound and the unchanged reference only has to call that one frame
silence.

**EpaDB could not be used**, contrary to the plan: what its files list as added sounds are almost
all empty placeholder rows (244 of 247); three are real.

**Folding extras into the neighbouring sounds (speechocean762 test).** The released coaching score
of every sound against the experts' marks, as released and with the two sounds next to each of the
1,233 reported extras raised to the top score:

| errors are | as released: AUC / errors caught at the "balanced" false-alarm rate | extras folded into neighbours |
|---|---|---|
| sounds scored below 2 (8,745) | 0.820 / 3,105 | 0.807 / 2,179 |
| sounds in the mispronunciation lists (1,392) | 0.955 / 1,157 | 0.932 / 1,101 |

Folding loses on both, as the outside developer found. Whatever detects extra speech, its
neighbours' grades should be left alone.

## The nine other languages

No annotated learner substitutions exist for them here, so the tiers are unverified on learners
outside English. On the FLEURS test recordings (native speech) with one near sound planted as the
expected one, the exact sound is right 91 % to 98 % of the time and the hint 96 % to 98 %, in all
ten languages (appendix). This shows the formula carries across languages for clean replacements.
It is an upper bound: English reaches 96 % on this test and 52 % on real learners.

## What did not work, or was dropped

- **Re-ranking the heard candidates with the articulatory attribute heads.** The heads alone name
  the annotated sound 34 % of the time on speechocean762 train, the candidate table 47 %; no
  mixture of the two beat the table alone.
- **A prior that prefers sounds close to the expected one.** Lowered accuracy at every weight
  tried (47 % down to 26 %).
- **A softmax over the candidates as the confidence.** Never reached 80 % accuracy at any
  coverage; the fitted logistic does.
- **Adding the contrast margin to the "which sound was off" score.** Area under the ROC curve for
  the experts' marks on speechocean762 train 0.8855 to 0.8882; not worth a change. Tier 1 is the
  released coaching score, unchanged.
- **The open contrast flag as a better error detector.** With `strict=True` it reports 15 % to 16 %
  of the annotated substitutions on L2-ARCTIC and EpaDB, about what the rating flag reports (18 %),
  at a similar rate on correct sounds (1.8 % to 2.9 %). It is offered as an option, not as an
  improvement ([tables/sound_feedback_open_contrast.json](tables/sound_feedback_open_contrast.json)).
- **Hint coverage on finely annotated speech** (the failed rule above).
- **Extra sounds on real learners** (22 % found).

## Deviations and things to know

- The swap lists of Japanese, French, German, Russian and Korean were regenerated with the audit's
  seed because their word-to-sound rules changed after the audit; their "shown probability" column
  therefore refers to a slightly different set of swaps than the contrast column.
- The pre-registration said EpaDB marks added sounds. It does not, in a usable way (see part 4).
  The label reader was corrected after the run; no other number depends on it.
- Before the run on speechocean762 test, the "errors caught at a false-alarm rate" figure of the
  folding comparison was changed to read the ROC curve, because the folded score has many ties.
  This was seen on the train split, not on the test.
- The table "what an app would actually show", the joint confidence and the open-contrast table
  were computed after the pre-registered run and are descriptive.
- One recording's posteriors are cached by the scorer under the audio alone. The first run of the
  carrier experiment therefore reported identical numbers with and without carrier; the cache is
  now cleared between conditions.
- `pronunciada/data/LICENSES_SHIPPED.json` (the per-language bundle lists) does not yet list the
  two new data files; they are documented in docs/LICENSING.md.
- After the owner's decision on what ships, the branch was trimmed: the extra-sound code moved
  from the package to `bench/`, its bars from the shipped data file to a results table, the
  `extras` argument and key were removed, the hint's default bar went from 0.8 to 0.9, and a tier
  under its bar is no longer returned by default. The evaluation code and every table are
  unchanged by this (the learner table was recomputed after the move and is identical).

## Reproduce

    python -m bench.sound_feedback.dump --set fleurs-train --lang all --n 400     # also fleurs-val, fleurs-test,
                                                                                  # so762-train, so762-test, l2arctic-test, epadb-test
    python -m bench.sound_feedback.contrast_fit                  # pronunciada/data/coach/contrast.json
    python -m bench.sound_feedback.fit_feedback                  # sound_feedback.json: heard, hint
    python -m bench.sound_feedback.extra_fit collect --lang all && python -m bench.sound_feedback.extra_fit fit
                                                                 # results/tables/sound_feedback_extra_bars.json (not shipped)
    python -m bench.sound_feedback.contrast_eval --split test    # part 1
    python -m bench.sound_feedback.learner_eval                  # parts 2 to 4
    python -m bench.sound_feedback.as_shown
    python -m bench.sound_feedback.planted_eval
    python -m bench.sound_feedback.isolated_words run && python -m bench.sound_feedback.isolated_words report

Tables: `results/tables/sound_feedback_*.json`. Tests: `tests/test_contrast.py`,
`tests/test_sound_feedback.py`; the full suite passes (1,273 passed, 2 skipped).

## Appendix A. Strict contrast score, every direction (FLEURS test)

✗ marks a direction below 85 % at 5 % native false alarms.

### English (250 recordings)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said æ, expected ɛ (ae e) | 120 | 674 | 91 % | 100 % | 96 % | 2.2 % | 0.998 |
| said ɛ, expected æ (ae e) | 120 | 566 | 98 % | 98 % | 98 % | 3.4 % | 0.998 |
| said ð, expected d (dh d) | 120 | 1044 | 85 % | 100 % | 98 % | 0.9 % | 0.999 |
| said d, expected ð (dh d) | 120 | 660 | 97 % | 100 % | 100 % | 2.3 % | 0.999 |
| said ð, expected z (dh z) | 120 | 769 | 91 % | 100 % | 99 % | 0.1 % | 1.000 |
| said z, expected ð (dh z) | 120 | 660 | 98 % | 100 % | 100 % | 0.8 % | 1.000 |
| said m, expected n (m n) | 120 | 410 | 98 % | 100 % | 100 % | 0.0 % | 1.000 |
| said n, expected m (m n) | 120 | 419 | 100 % | 100 % | 100 % | 0.2 % | 1.000 |
| said n, expected ŋ (n ng) | 120 | 255 | 89 % | 100 % | 100 % | 2.4 % | 0.999 |
| said ŋ, expected n (n ng) | 120 | 1479 | 76 % | 100 % | 99 % | 0.6 % | 0.999 |
| said ɹ, expected l (r l) | 120 | 1000 | 98 % | 100 % | 100 % | 1.6 % | 0.999 |
| said l, expected ɹ (r l) | 120 | 1133 | 98 % | 100 % | 98 % | 0.4 % | 1.000 |
| said s, expected ʃ (s sh) | 120 | 188 | 99 % | 100 % | 100 % | 3.2 % | 0.999 |
| said ʃ, expected s (s sh) | 120 | 1243 | 95 % | 99 % | 95 % | 0.2 % | 0.998 |
| said tense, expected lax (tense lax) | 120 | 1586 | 50 % | 96 % | 94 % | 2.1 % | 0.995 |
| said lax, expected tense (tense lax) | 120 | 1173 | 93 % | 99 % | 99 % | 3.8 % | 0.998 |
| said θ, expected s (th s) | 120 | 1243 | 94 % | 100 % | 98 % | 0.6 % | 1.000 |
| said s, expected θ (th s) | 120 | 175 | 99 % | 100 % | 99 % | 1.7 % | 1.000 |
| said v, expected b (v b) | 120 | 378 | 96 % | 100 % | 100 % | 1.1 % | 1.000 |
| said b, expected v (v b) | 120 | 486 | 98 % | 100 % | 100 % | 0.4 % | 1.000 |
| said v, expected w (v w) | 120 | 377 | 98 % | 100 % | 99 % | 1.6 % | 0.998 |
| said w, expected v (v w) | 120 | 486 | 92 % | 100 % | 99 % | 0.4 % | 1.000 |
| said voiced, expected voiceless (voicing) | 120 | 5092 | 80 % | 100 % | 98 % | 2.4 % | 0.997 |
| said voiceless, expected voiced (voicing) | 120 | 3674 | 75 % | 99 % | 97 % | 3.5 % | 0.998 |

### Mandarin (250 recordings)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said aspirated, expected plain (aspiration) | 120 | 3156 | 100 % | 99 % | 92 % | 1.0 % | 0.996 |
| said plain, expected aspirated (aspiration) | 120 | 1188 | 99 % | 99 % | 99 % | 4.9 % | 0.989 |
| said m, expected n (m n) | 120 | 182 | 94 % | 100 % | 99 % | 0.0 % | 1.000 |
| said n, expected m (m n) | 120 | 240 | 100 % | 100 % | 100 % | 1.7 % | 1.000 |
| said n, expected ŋ (n ng) | 120 | 1458 | 89 % | 96 % | 96 % | 4.1 % | 0.988 |
| said ŋ, expected n (n ng) | 120 | 1381 | 81 % | 95 % | 95 % | 4.6 % | 0.991 |
| said ʐ, expected l (r l) | 120 | 496 | 99 % | 100 % | 99 % | 1.4 % | 1.000 |
| said l, expected ʐ (r l) | 120 | 172 | 98 % | 100 % | 98 % | 0.6 % | 1.000 |
| said retroflex, expected dental (retroflex) | 120 | 560 | 95 % | 100 % | 100 % | 3.4 % | 0.998 |
| said dental, expected retroflex (retroflex) | 120 | 1454 | 88 % | 98 % | 96 % | 1.5 % | 0.991 |
| said y, expected u (y u) | 120 | 540 | 100 % | 100 % | 100 % | 0.6 % | 0.999 |
| said u, expected y (y u) | 120 | 462 | 100 % | 100 % | 100 % | 1.1 % | 1.000 |

Not a two-sound contrast, not covered: tone (reference point).

### Japanese (250 recordings; swap list regenerated with the same seed, the word-to-sound rules changed since the audit)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said geminate, expected single (gemination) | 120 | 5880 | 5 % | 92 % | 58 % | 0.4 % | 0.981 |
| said single, expected geminate (gemination) | 120 | 231 | 62 % | 90 % | 100 % | 48.5 % | 0.978 |
| said m, expected n (m n) | 120 | 1372 | 88 % | 97 % | 97 % | 0.4 % | 0.996 |
| said n, expected m (m n) | 120 | 765 | 97 % | 100 % | 100 % | 3.0 % | 0.998 |
| said s, expected ʃ (s sh) | 120 | 731 | 74 % | 100 % | 100 % | 3.3 % | 0.998 |
| said ʃ, expected s (s sh) | 120 | 987 | 58 % | 100 % | 98 % | 1.4 % | 0.997 |
| said voiced, expected voiceless (voicing) | 120 | 4793 | 95 % | 95 % | 89 % | 2.1 % | 0.983 |
| said voiceless, expected voiced (voicing) | 120 | 1857 | 76 % | 97 % | 99 % | 9.1 % | 0.991 |
| said long, expected short (vowel length) | 120 | 12012 | 7 % | 88 % | 72 % | 1.9 % | 0.977 |
| said short, expected long (vowel length) | 120 | 1360 | 32 % | 91 % | 98 % | 32.4 % | 0.971 |

### Spanish (250 recordings)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said m, expected n (m n) | 120 | 774 | 99 % | 100 % | 99 % | 0.0 % | 1.000 |
| said n, expected m (m n) | 120 | 717 | 100 % | 100 % | 100 % | 0.1 % | 1.000 |
| said trill, expected tap (tap trill) | 120 | 1713 | 72 % | 88 % | 82 % | 1.1 % | 0.979 |
| said tap, expected trill (tap trill) | 120 | 207 | 97 % | 88 % | 98 % | 15.9 % | 0.982 |
| said voiced, expected voiceless (voicing) | 120 | 3575 | 100 % | 100 % | 100 % | 0.4 % | 1.000 |
| said voiceless, expected voiced (voicing) | 120 | 2589 | 100 % | 100 % | 99 % | 0.5 % | 1.000 |

### French (250 recordings; swap list regenerated with the same seed, the word-to-sound rules changed since the audit)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said front, expected back (front back) | 120 | 1263 | 96 % | 99 % | 98 % | 0.9 % | 0.999 |
| said back, expected front (front back) | 120 | 900 | 98 % | 100 % | 100 % | 1.8 % | 1.000 |
| said m, expected n (m n) | 120 | 417 | 100 % | 100 % | 100 % | 0.0 % | 1.000 |
| said n, expected m (m n) | 120 | 596 | 99 % | 100 % | 100 % | 0.3 % | 1.000 |
| said close, expected open (mid vowels) | 120 | 1778 | 78 % | 95 % | 96 % | 6.0 % | 0.987 |
| said open, expected close (mid vowels) | 120 | 1908 | 82 % | 97 % | 98 % | 5.8 % | 0.992 |
| said nasal, expected oral (nasal) | 120 | 3620 | 57 % | 100 % | 99 % | 0.4 % | 1.000 |
| said oral, expected nasal (nasal) | 120 | 1623 | 87 % | 100 % | 99 % | 2.6 % | 0.999 |
| said rounded, expected unrounded (round front) | 120 | 3855 | 95 % | 100 % | 96 % | 0.4 % | 0.999 |
| said unrounded, expected rounded (round front) | 120 | 900 | 100 % | 100 % | 100 % | 2.9 % | 0.999 |
| said s, expected ʃ (s sh) | 134 | 114 | 100 % | 100 % | 100 % | 5.3 % | 0.999 |
| said ʃ, expected s (s sh) | 106 | 1503 | 99 % | 100 % | 94 % | 0.1 % | 1.000 |
| said voiced, expected voiceless (voicing) | 120 | 5084 | 93 % | 99 % | 98 % | 2.7 % | 0.998 |
| said voiceless, expected voiced (voicing) | 120 | 2837 | 96 % | 99 % | 98 % | 4.1 % | 0.996 |

### German (250 recordings; swap list regenerated with the same seed, the word-to-sound rules changed since the audit)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said devoiced, expected voiced (final devoicing) | 153 | 2583 | 43 % | 36 % ✗ | 48 % | 7.0 % | 0.811 |
| said front, expected back (front back) | 120 | 1630 | 98 % | 100 % | 100 % | 0.2 % | 1.000 |
| said back, expected front (front back) | 120 | 290 | 100 % | 100 % | 100 % | 2.4 % | 1.000 |
| said ç, expected ʃ (ich isch) | 120 | 435 | 98 % | 100 % | 99 % | 0.0 % | 1.000 |
| said ʃ, expected ç (ich isch) | 120 | 346 | 93 % | 100 % | 100 % | 0.9 % | 1.000 |
| said m, expected n (m n) | 120 | 615 | 83 % | 100 % | 98 % | 0.0 % | 1.000 |
| said n, expected m (m n) | 120 | 422 | 98 % | 100 % | 100 % | 1.9 % | 1.000 |
| said n, expected ŋ (n ng) | 120 | 155 | 99 % | 100 % | 100 % | 7.7 % | 0.998 |
| said ŋ, expected n (n ng) | 120 | 2388 | 36 % | 98 % | 94 % | 0.7 % | 0.997 |
| said rounded, expected unrounded (round front) | 120 | 3742 | 80 % | 100 % | 95 % | 0.1 % | 1.000 |
| said unrounded, expected rounded (round front) | 120 | 290 | 99 % | 100 % | 100 % | 3.8 % | 1.000 |
| said s, expected ʃ (s sh) | 120 | 435 | 75 % | 96 % | 98 % | 29.7 % | 0.987 |
| said ʃ, expected s (s sh) | 120 | 956 | 58 % | 99 % | 68 % | 0.7 % | 0.991 |
| said voiced, expected voiceless (voicing) | 120 | 3796 | 89 % | 97 % | 95 % | 3.1 % | 0.991 |
| said voiceless, expected voiced (voicing) | 120 | 3588 | 98 % | 93 % | 98 % | 12.8 % | 0.986 |
| said long, expected short (vowel length) | 120 | 1475 | 39 % | 67 % ✗ | 80 % | 9.2 % | 0.944 |
| said short, expected long (vowel length) | 120 | 1184 | 57 % | 79 % ✗ | 87 % | 19.6 % | 0.922 |

### Italian (250 recordings)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said m, expected n (m n) | 120 | 1053 | 100 % | 100 % | 100 % | 0.0 % | 1.000 |
| said n, expected m (m n) | 120 | 608 | 100 % | 100 % | 100 % | 0.3 % | 1.000 |
| said close, expected open (mid vowels) | 82 | 989 | 91 % | 84 % ✗ | 95 % | 37.0 % | 0.947 |
| said open, expected close (mid vowels) | 120 | 3557 | 28 % | 77 % ✗ | 62 % | 3.5 % | 0.964 |
| said s, expected ʃ (s sh) | 187 | 55 | 98 % | 99 % | 99 % | 3.6 % | 0.996 |
| said ʃ, expected s (s sh) | 53 | 1478 | 72 % | 96 % | 96 % | 0.3 % | 0.998 |
| said voiced, expected voiceless (voicing) | 120 | 5063 | 87 % | 98 % | 98 % | 0.7 % | 0.997 |
| said voiceless, expected voiced (voicing) | 120 | 2252 | 96 % | 100 % | 99 % | 1.1 % | 0.999 |

Not a two-sound contrast, not covered: consonant doubling (fato / fatto).

### Portuguese (250 recordings)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said m, expected n (m n) | 120 | 601 | 87 % | 100 % | 97 % | 0.7 % | 0.999 |
| said n, expected m (m n) | 120 | 829 | 99 % | 100 % | 100 % | 3.3 % | 0.999 |
| said close, expected open (mid vowels) | 120 | 542 | 79 % | 83 % ✗ | 98 % | 47.2 % | 0.955 |
| said open, expected close (mid vowels) | 120 | 4659 | 11 % | 89 % | 63 % | 1.4 % | 0.976 |
| said s, expected ʃ (s sh) | 168 | 76 | 99 % | 62 % ✗ | 100 % | 26.3 % | 0.956 |
| said ʃ, expected s (s sh) | 72 | 1064 | 35 % | 86 % | 76 % | 0.8 % | 0.951 |
| said strong r, expected tap (tap trill) | 61 | 539 | 48 % | 98 % | 79 % | 0.0 % | 0.996 |
| said tap, expected strong r (tap trill) | 179 | 62 | 100 % | 99 % | 99 % | 11.3 % | 0.999 |
| said voiced, expected voiceless (voicing) | 120 | 6518 | 81 % | 98 % | 92 % | 0.8 % | 0.996 |
| said voiceless, expected voiced (voicing) | 120 | 2883 | 94 % | 100 % | 98 % | 3.7 % | 0.998 |

Not a two-sound contrast, not covered: nasal / oral vowel (lã / lá).

### Russian (250 recordings; swap list regenerated with the same seed, the word-to-sound rules changed since the audit)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said devoiced, expected voiced (final devoicing) | 134 | 3062 | 81 % | 81 % ✗ | 75 % | 4.2 % | 0.966 |
| said soft, expected hard (hard soft) | 120 | 8233 | 57 % | 90 % | 81 % | 3.3 % | 0.975 |
| said hard, expected soft (hard soft) | 97 | 1596 | 94 % | 90 % | 100 % | 19.3 % | 0.981 |
| said m, expected n (m n) | 120 | 1290 | 92 % | 100 % | 98 % | 0.3 % | 0.999 |
| said n, expected m (m n) | 120 | 466 | 99 % | 100 % | 100 % | 1.3 % | 1.000 |
| said s, expected ʂ (s sh) | 120 | 239 | 66 % | 100 % | 100 % | 0.0 % | 1.000 |
| said ʂ, expected s (s sh) | 120 | 1246 | 80 % | 100 % | 100 % | 0.2 % | 1.000 |
| said reduced, expected full (unstressed vowel) | 240 | 4071 | 58 % | 83 % ✗ | 89 % | 11.8 % | 0.955 |
| said voiced, expected voiceless (voicing) | 118 | 4612 | 55 % | 100 % | 97 % | 1.3 % | 0.999 |
| said voiceless, expected voiced (voicing) | 120 | 2977 | 98 % | 100 % | 98 % | 3.6 % | 0.998 |

### Korean (250 recordings; swap list regenerated with the same seed, the word-to-sound rules changed since the audit)

| said / expected | swaps | native positions | shown probability at 5 % native false alarms | contrast score at 5 % native false alarms | score < 0.5: swaps flagged | native sounds flagged | AUC |
|---|---|---|---|---|---|---|---|
| said aspirated, expected plain (aspiration) | 120 | 4398 | 83 % | 53 % ✗ | 57 % | 6.1 % | 0.911 |
| said plain, expected aspirated (aspiration) | 120 | 813 | 98 % | 79 % ✗ | 95 % | 38.1 % | 0.930 |
| said ɔ, expected o (eo o) | 120 | 962 | 58 % | 98 % | 94 % | 3.0 % | 0.995 |
| said o, expected ɔ (eo o) | 120 | 1591 | 68 % | 98 % | 98 % | 4.1 % | 0.997 |
| said m, expected n (m n) | 120 | 981 | 71 % | 99 % | 97 % | 0.7 % | 0.999 |
| said n, expected m (m n) | 120 | 636 | 85 % | 100 % | 100 % | 2.7 % | 0.998 |
| said n, expected ŋ (n ng) | 120 | 833 | 65 % | 95 % | 95 % | 4.6 % | 0.987 |
| said ŋ, expected n (n ng) | 120 | 1524 | 38 % | 98 % | 98 % | 4.4 % | 0.992 |

## Appendix B. Planted near sounds in native speech (FLEURS test)

| language | planted | exact sound right | at confidence ≥ 0.8: given for / right | hint right | at confidence ≥ 0.9: given for / right |
|---|---|---|---|---|---|
| English | 1453 | 96 % | 52 % / 99.7 % | 98 % | 85 % / 99.8 % |
| Mandarin | 1491 | 96 % | 46 % / 100.0 % | 98 % | 76 % / 98.7 % |
| Japanese | 1433 | 92 % | 23 % / 99.7 % | 96 % | 59 % / 99.4 % |
| Spanish | 1491 | 98 % | 54 % / 99.9 % | 98 % | 72 % / 99.9 % |
| French | 1465 | 95 % | 57 % / 99.5 % | 98 % | 82 % / 99.4 % |
| German | 1410 | 91 % | 41 % / 99.8 % | 98 % | 65 % / 99.6 % |
| Italian | 1473 | 97 % | 47 % / 99.9 % | 98 % | 82 % / 99.3 % |
| Portuguese | 1446 | 93 % | 41 % / 100.0 % | 97 % | 76 % / 99.3 % |
| Russian | 1404 | 93 % | 35 % / 99.8 % | 97 % | 72 % / 99.0 % |
| Korean | 1435 | 94 % | 26 % / 99.5 % | 97 % | 69 % / 99.2 % |

## Appendix C. Extra sounds on practice data (FLEURS train)

| language | native gaps | planted | planted found at the bar | named sound right |
|---|---|---|---|---|
| English | 13458 | 560 | 87 % | 95 % |
| Mandarin | 12700 | 474 | 83 % | 97 % |
| Japanese | 14900 | 578 | 84 % | 93 % |
| Spanish | 18225 | 549 | 78 % | 99 % |
| French | 14463 | 559 | 91 % | 98 % |
| German | 17208 | 534 | 82 % | 87 % |
| Italian | 18594 | 563 | 89 % | 96 % |
| Portuguese | 16242 | 549 | 80 % | 95 % |
| Russian | 17061 | 580 | 66 % | 92 % |
| Korean | 15426 | 574 | 82 % | 91 % |
