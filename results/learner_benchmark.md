# Benchmark on real learner speech

Date of the runs: 23 November 2026; TonePerfect, OpenPronounce 0.4.0 and the combined score added on 25 November; TonePerfect completed on speechocean762 and run on Heroico on 26 November (UTC). Every number on this page was measured on recordings of real
learners and native speakers; there is no synthetic speech in it. All systems were scored on the same
recordings with the same labels; nothing was fitted, tuned or selected on any of this data. The
metric definitions for the new German data were committed (fee7f47) before any system was run on it.

**Scope.** The comparison covers complete pronunciation-assessment systems: packaged systems (library,
app or API) that take a recording and the text that was read and return scores at sound, word and
sentence level. Single-task research models, general speech models and small hobby tools are outside
its scope. One reference row, "ZIPA alone", is added: it is the phone model Pronunciada is built on,
scored without any of Pronunciada's components, and shows what Pronunciada adds to its backbone. It is
not an assessment system.

Reproduce every table from the cached outputs:
`python -m bench.learnerbench.report` (full sets) and the same
with `--only chivox` (Chivox) and `--only toneperfect` (TonePerfect). Generated tables:
`results/tables/learner_benchmark_results.json`, `learner_benchmark_tables.md` (every row, every
system, intervals and paired differences), `learner_benchmark_sample.json` / `_sample_tables.md`,
`learner_benchmark_systems.json`, `learner_benchmark_cost/`.

## Added on 30 November 2026: Chivox on the full sets

Until now Chivox had been measured on a free pilot of 299 speechocean762 and 299 OMPAL test recordings.
On 30 November the rest was sent with paid credits (`results/prereg_2026-11-28.md`, amendment 13, written
before any new answer was requested): 2,201 more speechocean762 and 446 more OMPAL recordings, one request
each. Chivox answered all of them, so it is now scored on the full sets: all 2,500 speechocean762 test
recordings and all 745 OMPAL test recordings. Nothing about Pronunciada changed. Chivox still receives
64 kbit/s MP3, the only format its endpoint accepts, and its English sentence engine still returns no
score for single sounds.

| | pilot (299 + 299) | full sets (2,500 + 745) |
|---|---|---|
| comparisons with Chivox: Pronunciada significantly better / level / significantly worse | 16 / 2 / 0 | 17 / 1 / 0 |
| overall score on English and Mandarin, Pronunciada against Chivox | 0.793 against 0.679 (+0.113) | 0.808 against 0.676 (+0.132, p < 0.001) |
| English words, Pearson | 0.634 against 0.517 | 0.674 against 0.494 |
| English sentence accuracy, Pearson | 0.783 against 0.529 | 0.795 against 0.488 |
| Mandarin characters with any error, AUC | 0.880 against 0.690 | 0.862 against 0.694 |
| Mandarin sentence fluency, Pearson (learners) | 0.563 against 0.620, p 0.34 | 0.594 against 0.636, p 0.34 |

The row that moved from level to significantly better is the rank correlation of English word scores
(0.429 against 0.380, p < 0.001 on 15,967 words; on the pilot's 1,909 words p was 0.056). Mandarin sentence
fluency is the one row where Chivox's figure is higher, and the difference is not significant.

**Across all tables:** 163 comparisons with Azure, both OpenPronounce 1.1 models, Lingolix, TonePerfect and
Chivox. Pronunciada's default 52 MB model is significantly better in 119, level in 44 and significantly
worse in none (118, 45 and 0 before this run). Chivox's rows are in
`results/tables/learner_benchmark_sample.json` and `learner_benchmark_sample_tables.md`, and its own report
is `results/chivox_live.md`. The sample table further down this page is the pilot and is kept as a record.

## Added on 29 November 2026, evening: every Pronunciada row scored again after a fix to the pitch tracker

The pitch tracker let rounding noise decide the pitch in digital silence, so a recording with stretches of
exact zeros could change its tone and stress scores when made one part in a million louder
([f0_silence_2026-11.md](f0_silence_2026-11.md)). The fix was adopted before any test was re-scored
([prereg_2026-11-28.md](prereg_2026-11-28.md), amendment 12), and every Pronunciada row of every generated
table was then computed again for both models at commit `775e90c`: all 22,870 recordings, from scratch.

Nothing in the comparison moved: 118 comparisons significantly better, 45 with no significant difference and
none significantly worse, of 163, before and after, and the same per system; the overall score is 0.831
before and after. Of all the numbers in the generated tables, 28 differ at all and four by 0.0005 or more;
those four are p-values of the 52 MB model against the full model on OMPAL. A sentence takes about 4 to 5 ms
longer: 61 ms where it was 57 ms (4 threads), 126 ms where it was 121 ms (1 thread); the figures in
section 5 below are the ones measured on 23 November and are not updated here.

## Added on 29 November 2026, midday: the 52 MB model is Pronunciada's main system

From Pronunciada 1.1.5 the default model is a 52 MB copy of the backbone
([small_model_2026-11-29.md](small_model_2026-11-29.md)) and the 71 MB int8 model is gone. The generated
tables (`tables/learner_benchmark_*.json`, `*_tables.md`) and the benchmark page now compare every system
with that model; the full 260 MB model, which was "Pronunciada" in everything below this section, has the
column the int8 model had. This was decided after both models had been scored
([prereg_2026-11-28.md](prereg_2026-11-28.md), amendment 11).

| | 52 MB model (default) | full model |
|---|---|---|
| Overall score, six languages | 0.831 | 0.830 (p 0.78) |
| Overall score, pre-registered formula with L3HK | 0.719 | 0.720 (p 0.78) |
| The 163 comparisons with other systems: better / level / worse | 118 / 45 / 0 | 119 / 44 / 0 |
| speechocean762, sentence accuracy (C) | 0.854 | 0.854 |
| LeaP German | 0.903 | 0.907 |
| L2FOC French | 0.905 | 0.905 |
| L3HK French / German / Spanish (speaker C) | 0.557 / 0.532 / 0.489 | 0.555 / 0.534 / 0.493 |

The comparison that changed class: LeaP German, items read exactly as printed, against OpenPronounce
(0.953 against 0.730, p = 0.053; the full model has 0.966, p = 0.045). Three of 76 rows differ
significantly between the two models, two in the 52 MB model's favour.

How it was run: the 52 MB model on 29 November, the laptop tests at commit f1742cb with the file passed to
the scorer, L3HK on cloud machines at 300532c (1.1.4). A full-model control on the same cloud machines
gave the stored outputs again, except three short French clips that the short-clip fix of 29 November
changes; those three were replaced, which moves the full model's L3HK French row from 0.553 to 0.555.
A sample scored through the released default gave the same scores as the file passed explicitly.
The sections below keep their text and their numbers as written; they describe the full model.

## Added on 29 November 2026: English sounds by rank order, and fewer false alarms on native words

Three English changes (amendment 9 of `results/prereg_2026-11-28.md`) and their rollout to six more
languages (amendment 10), each written down before its tests were re-scored, each test scored once.
They are not blind: every one answers a row where Pronunciada was significantly behind.

**English sounds, speechocean762 test.** Four sounds in five are scored exactly 2 by the experts, so
rank order turns on whether a sound is below 2. The reported sound score now reads a model for that
question (`sound_E2_rank`):

| | before | now | OpenPronounce 1.1.0 | OpenPronounce distilled | Azure |
|---|---|---|---|---|---|
| Spearman | 0.477 | 0.501 | 0.482 (p < 0.001) | 0.496 (p 0.23) | 0.339 (p < 0.001) |
| Pearson | 0.705 | 0.698 | 0.534 (p < 0.001) | 0.563 (p < 0.001) | 0.538 (p < 0.001) |

The row that was a significant loss (Spearman against the distilled model) is level, and the row against
OpenPronounce's default model became a significant win. Pearson fell by 0.007, as expected from the
training folds (-0.012 there). Marked sounds are also found better: L2-ARCTIC 0.763 -> 0.773, EpaDB
0.752 -> 0.755 (area under the ROC curve).

**Across all tables:** 163 comparisons with Azure, both OpenPronounce 1.1 models, Lingolix, TonePerfect and
Chivox; Pronunciada is significantly better in 119, level in 44 and significantly worse in none.

**Native words flagged, and changed words found (changed-word benchmark against Azure, FLEURS test).**
The word probability of a word whose reference pronunciation is a guess (read by letter rules, a number,
an abbreviation) now needs stronger evidence, in seven languages; and in English and Spanish the stress
factor is weighted by how reliable the pitch evidence is for the word, as German's already was.

| language | native words flagged, before -> now | Azure | a word one sound off, AUC before -> now |
|---|---|---|---|
| English | 3.35 % -> 2.71 % | 2.19 % (p 0.12; was p 0.002) | 0.981 -> 0.984 |
| Spanish | 2.14 % -> 1.30 % | 1.76 % | 0.994 -> 0.995 |
| French | 2.66 % -> 1.91 % | 2.05 % | 0.986 -> 0.990 |
| German | 3.97 % -> 3.39 % | 4.86 % (now p 0.004) | 0.979 -> 0.979 |
| Italian | 2.26 % -> 1.99 % | 3.66 % | 0.979 -> 0.983 |
| Portuguese | 2.37 % -> 1.92 % | 2.04 % | 0.967 -> 0.970 |
| Russian | 4.51 % -> 3.93 % | 5.42 % (now p 0.008) | 0.909 -> 0.913 |

Against Azure the scoreboard now reads 55 significantly ahead, 18 not significantly different in
Pronunciada's favour or level, 11 not significantly different in Azure's favour, and none
significantly behind, out of 84. Japanese, Korean and Mandarin are not touched by these changes; they
were re-scored with the current code in the same run, and their figures moved by 0.007 at most.

**A French fix made after these runs (issue #10), and what it cost.** A lone short French word was often
scored low on native speech, because on half a second of audio the speech model does not hear a nasal
vowel as nasal. French clips with at most 1.2 s of speech are now heard after short stretches of native
French (commit 4611317; tuning: isolated words cut from FLEURS validation). This
was not pre-registered: it answers a user's report. 15 of the 562 L2FOC French recordings and 9 of the
396 French Common Voice clips are that short, and both sets were scored again once: L2FOC French
0.910 -> 0.905, French Common Voice (rejected against accepted clips) 0.792 -> 0.789, and the overall
score 0.831 -> 0.830. No verdict in any table changes.

**A side effect seen in the same re-score.** Reviewers of Common Voice often reject a clip because a
number or a name was misread, and those are the words that now need stronger evidence. The Common Voice
figures that read the word probabilities (secondary rows, not in any tally) fell in five languages, for
example Spanish 0.765 -> 0.746 and Portuguese 0.770 -> 0.740; English rose (0.731 -> 0.735). The primary
rows read the sentence probability and did not move.

Known costs, stated before the runs: a guessed word, number or abbreviation that is only one sound off
is caught less often (English tuning clips: 70 % of the time where it was 87 %), and English stress
errors are found slightly less well by the word probability (0.883 -> 0.874 on tuning clips; the stress
score itself is unchanged).

## Added late on 28 November 2026: a Mandarin score per character

Not a blind change: the OMPAL result published earlier that day was the reason for it. Pronunciada's
characters ranked worse than TonePerfect's (any error 0.789 against 0.845, tone-only error 0.777 against
0.851) because Pronunciada had no score per character; its word probability stood in for one.
`SyllableResult.prob` now gives one (`pronunciada/char_score.py`), fitted on the teacher marks of the 28
OMPAL learners who are not in the test. The change and the rule for the single run on the test speakers
were written down first (`results/prereg_2026-11-28.md`, amendment 8). The test recordings were scored
once, at commit aefad16.

OMPAL test, 21 speakers, 8,156 characters, area under the ROC curve; p from the paired speaker bootstrap
against Pronunciada's new score:

| characters with | Pronunciada, per character | Pronunciada, word probability (before) | TonePerfect | Azure |
|---|---|---|---|---|
| any error | 0.862 | 0.789 | 0.845 (p 0.22) | 0.704 (p < 0.001) |
| a tone error only | 0.855 | 0.777 | 0.851 (p 0.76) | 0.679 (p < 0.001) |
| a consonant or vowel error | 0.896 | 0.851 | 0.819 (p < 0.001) | 0.822 (p < 0.001) |

On the 299 recordings Chivox answered (3,022 characters): any error 0.880 against Chivox 0.690, tone only
0.874 against 0.660, consonant or vowel 0.909 against 0.828 (p < 0.01 in each).

What this does and does not show:

- The two rows where TonePerfect was significantly ahead are now level, with Pronunciada's figure the
  higher one; on consonant and vowel errors Pronunciada is significantly ahead.
- Pronunciada's score is fitted on learners from the same corpus as the test: same prompts, same
  teachers, other speakers. TonePerfect states that it used other OMPAL recordings too. Azure and Chivox
  did not. So this is a result about new speakers of a known corpus. There is no second Mandarin learner
  corpus with teacher marks to test either system on.
- On the development learners, cross-validated by speaker, the same score reached 0.870 / 0.868 / 0.878,
  so the test speakers came out within 0.02 of what the tuning data predicted.
- Nothing else in the package changed: word, sentence and tone outputs are identical with and without
  the new score, and so is the overall multilingual score, which reads sentence scores.

Across all tables Pronunciada is now significantly better in 118 of 163 comparisons, level in 44 and
significantly worse in 1 (English sounds by rank order, against OpenPronounce's distilled model).

## Added on 28 November 2026: a new Pronunciada, three more corpora, French and Italian

**Read this first.** Everything from "Added on 25 November 2026" down describes the run of 25 November
(Pronunciada 1.1.0) and keeps its numbers. The current number of every row, with intervals and paired
differences, is in `tables/learner_benchmark_tables.md` and on https://pronunciada.dev/benchmarks/.
This section says what changed and gives the new rows.

**How it was run.** The design of the new tests, the Pronunciada version to score and the stopping rule
were written down before anything was scored: `results/prereg_2026-11-28.md`, with five amendments,
each committed before the step it describes. Every system was scored once and the report was run once
(a second run only added one summary and reproduced the first exactly).

**What changed.**

- **Pronunciada**: the main branch at commit 62989b7, after release 1.1.1 (model fingerprint
  541e564df456cebd).
  - English: new sound, word and sentence scores (`sound_E2`, `word_reg_r7`, `sentence_r20`), all
    fitted on speechocean762 train.
  - German, Spanish, French: the sentence total loses up to one point when a recording sounds clearly
    non-native (`pronunciada/nativeness.py`). The model behind it was trained on Common Voice
    train-split speakers who state a native or a non-native accent; none of them is in a test here.
  - German: silence is added around a recording with short margins. This setting was chosen after its
    effect on LeaP German had been seen, so LeaP German is not a blind test of it.
- **Wrong-sound rows (L2-ARCTIC, EpaDB)**: Pronunciada's sounds are ranked by its 0 to 2 sound score,
  as for every other system. Ranked by its acceptance probability, as before, the same run gives
  0.712 and 0.723.
- **SPLLOC2** (Spanish; TalkBank, non-commercial, on the laptop only): 60 English-speaking learners
  and 15 native speakers telling two picture stories; 4,486 utterances. Open systems only.
- **L3HK** (French, German, Spanish; CC BY 4.0): Cantonese-speaking learners telling a picture story,
  each rated for nativeness by native listeners. About a third of the learners were set aside for
  fitting before any scoring (`bench.learners.l3hk.part`); nothing fitted on them was kept, and the
  figures are on the other 455 learners. Open systems only in this round.
- **L2FOC** (French and Italian; ORTOLANG, CC BY-SA), added the same evening under amendment 7 of the
  plan, written before any of it was scored: native speakers and learners read the same 18-turn
  dialogue. French: 18 natives, 18 Italian-speaking learners, 562 turns. Italian: 14 natives, 18
  French-speaking learners, 505 turns. Open systems only. For it the Italian sentence total also
  reads the nativeness score (decided before any Italian learner recording was scored); the released
  1.1.2 has that setting. Every other row was scored at 62989b7, which gives the same scores on
  them as 1.1.2.
- **Overall multilingual score**: six languages. Spanish is the mean of Heroico and SPLLOC2; French
  and Italian are their L2FOC tests. As fixed before the first run the score had the three L3HK
  tests instead (French through L3HK alone, German the mean of LeaP and L3HK German, Spanish the mean
  of three). They were taken out after the results were seen, because no system is far from chance
  on them (`results/prereg_2026-11-28.md`, amendment 6). Both versions are in the results file and in
  the tables below.

**Outcome.**

- The overall multilingual score is higher than every other system's, and the difference is
  significant against each: OpenPronounce +0.171 (0.845 against 0.674 over the five languages both
  support, p < 0.001; not significant on 25 November), Azure +0.107, Lingolix +0.119, TonePerfect
  +0.095, Chivox +0.111. With L3HK in the score and without L2FOC, as fixed before the first run, the
  difference to OpenPronounce is +0.044 (0.709 against 0.665, p < 0.001). It stays significant in every other construction of the score
  (`tables/learner_benchmark_combined_variants*.json`).
- L2FOC: French 0.910 against 0.669 for OpenPronounce and 0.705 for ZIPA alone; Italian 0.738 against
  0.480 and 0.518 (all differences p < 0.001).
- Of the 163 comparisons with Azure, both OpenPronounce 1.1 models, Lingolix, TonePerfect and
  Chivox, Pronunciada is significantly better in 116 and significantly worse in 3 (25 November: 89
  and 9). The three: English sounds by rank order against OpenPronounce's distilled model (0.477
  against 0.496), and two Mandarin character rows against TonePerfect.
- Where it is behind without significance: the three L3HK tests, where no system is far from chance
  (Pronunciada 0.553 / 0.534 / 0.493 in French / German / Spanish; OpenPronounce 0.579 / 0.571 /
  0.489; ZIPA alone 0.594 / 0.594 / 0.539), and English sentence fluency and prosody against
  OpenPronounce's distilled model.
- One earlier row went down: LeaP English, natives against learners, 0.829 to 0.804 (still ahead of
  OpenPronounce, 0.714).

### Spanish: SPLLOC2

| test | metric | speakers | items | Pronunciada | Pronunciada int8 | OpenPronounce 1.1.0 | ZIPA alone |
|---|---|---|---|---|---|---|---|
| SPLLOC2 picture stories: native vs learner, same story | AUC | 75 | 4486 | 0.884 [0.835, 0.925] | 0.883 [0.835, 0.924]; Δ +0.001, p 0.398 | 0.742 [0.693, 0.790]; Δ +0.142, p < 0.001 | 0.615 [0.553, 0.672]; Δ +0.269, p < 0.001 |
| SPLLOC2 picture stories: native vs learner, same story | speaker_AUC | 75 | 4486 | 0.983 [0.953, 1.000] | 0.983 [0.953, 1.000]; Δ +0.000, p 1.000 | 0.936 [0.870, 0.984]; Δ +0.048, p 0.004 | 0.809 [0.685, 0.914]; Δ +0.174, p < 0.001 |
| SPLLOC2: native vs Year 10 learners | AUC | 35 | 1968 | 0.939 [0.906, 0.966] | 0.939 [0.906, 0.966]; Δ -0.000, p 0.934 | 0.859 [0.815, 0.899]; Δ +0.080, p < 0.001 | 0.755 [0.696, 0.811]; Δ +0.184, p < 0.001 |
| SPLLOC2: native vs Year 13 learners | AUC | 35 | 2269 | 0.923 [0.885, 0.954] | 0.923 [0.886, 0.953]; Δ +0.000, p 0.996 | 0.783 [0.736, 0.827]; Δ +0.140, p < 0.001 | 0.627 [0.561, 0.691]; Δ +0.295, p < 0.001 |
| SPLLOC2: native vs undergraduate learners | AUC | 35 | 2343 | 0.810 [0.740, 0.870] | 0.807 [0.738, 0.868]; Δ +0.003, p 0.095 | 0.622 [0.556, 0.683]; Δ +0.188, p < 0.001 | 0.505 [0.438, 0.568]; Δ +0.305, p < 0.001 |
| SPLLOC2: native vs learner, learner audio not MP3-equalised | AUC | 75 | 4486 | 0.884 [0.835, 0.924] | 0.883 [0.834, 0.923]; Δ +0.001, p 0.305 | 0.747 [0.697, 0.793]; Δ +0.137, p < 0.001 | 0.614 [0.554, 0.670]; Δ +0.270, p < 0.001 |
### French and Italian: L2FOC

| test | metric | speakers | items | Pronunciada | Pronunciada int8 | OpenPronounce 1.1.0 | ZIPA alone |
|---|---|---|---|---|---|---|---|
| L2FOC French read-aloud: native vs learner, same turn | AUC | 36 | 562 | 0.910 [0.863, 0.951] | 0.898 [0.847, 0.942]; Δ +0.012, p 0.039 | 0.669 [0.595, 0.742]; Δ +0.242, p < 0.001 | 0.705 [0.626, 0.782]; Δ +0.205, p < 0.001 |
| L2FOC French read-aloud: native vs learner, same turn | speaker_AUC | 36 | 562 | 0.991 [0.963, 1.000] | 0.991 [0.963, 1.000]; Δ +0.000, p 1.000 | 0.769 [0.598, 0.916]; Δ +0.222, p < 0.001 | 0.843 [0.698, 0.954]; Δ +0.148, p 0.004 |
| L2FOC Italian read-aloud: native vs learner, same turn | AUC | 32 | 505 | 0.738 [0.638, 0.824] | 0.737 [0.637, 0.823]; Δ +0.000, p 0.989 | 0.480 [0.380, 0.578]; Δ +0.258, p < 0.001 | 0.518 [0.405, 0.631]; Δ +0.220, p < 0.001 |
| L2FOC Italian read-aloud: native vs learner, same turn | speaker_AUC | 32 | 505 | 0.901 [0.766, 0.992] | 0.885 [0.745, 0.988]; Δ +0.016, p 0.594 | 0.480 [0.271, 0.698]; Δ +0.421, p < 0.001 | 0.524 [0.318, 0.733]; Δ +0.377, p < 0.001 |

### French, German, Spanish: L3HK

| test | metric | speakers | items | Pronunciada | Pronunciada int8 | OpenPronounce 1.1.0 | ZIPA alone |
|---|---|---|---|---|---|---|---|
| L3HK French: learners' nativeness ratings | speaker_C | 126 | 946 | 0.553 [0.494, 0.611] | 0.546 [0.483, 0.607]; Δ +0.007, p 0.530 | 0.579 [0.513, 0.641]; Δ -0.026, p 0.268 | 0.594 [0.535, 0.652]; Δ -0.041, p 0.144 |
| L3HK French: learners' nativeness ratings | speaker_Spearman | 126 | 946 | 0.154 [-0.030, 0.328] | 0.141 [-0.047, 0.318]; Δ +0.012, p 0.687 | 0.238 [0.049, 0.412]; Δ -0.084, p 0.206 | 0.277 [0.101, 0.437]; Δ -0.123, p 0.133 |
| L3HK French without Level-II learners | speaker_C | 58 | 467 | 0.554 [0.470, 0.635] | 0.557 [0.465, 0.645]; Δ -0.003, p 0.874 | 0.578 [0.473, 0.681]; Δ -0.025, p 0.560 | 0.587 [0.497, 0.672]; Δ -0.034, p 0.438 |
| L3HK French without Level-II learners | speaker_Spearman | 58 | 467 | 0.169 [-0.088, 0.410] | 0.176 [-0.092, 0.420]; Δ -0.007, p 0.870 | 0.206 [-0.081, 0.472]; Δ -0.036, p 0.740 | 0.258 [-0.012, 0.491]; Δ -0.088, p 0.485 |
| L3HK German: learners' nativeness ratings | speaker_C | 156 | 1625 | 0.534 [0.478, 0.589] | 0.536 [0.482, 0.589]; Δ -0.002, p 0.755 | 0.571 [0.518, 0.625]; Δ -0.037, p 0.107 | 0.594 [0.544, 0.644]; Δ -0.060, p 0.086 |
| L3HK German: learners' nativeness ratings | speaker_Spearman | 156 | 1625 | 0.100 [-0.062, 0.262] | 0.103 [-0.055, 0.261]; Δ -0.003, p 0.825 | 0.205 [0.047, 0.355]; Δ -0.105, p 0.108 | 0.272 [0.118, 0.413]; Δ -0.172, p 0.091 |
| L3HK Spanish: learners' nativeness ratings | speaker_C | 173 | 1331 | 0.493 [0.441, 0.545] | 0.487 [0.436, 0.538]; Δ +0.006, p 0.368 | 0.489 [0.437, 0.540]; Δ +0.004, p 0.870 | 0.539 [0.486, 0.592]; Δ -0.046, p 0.098 |
| L3HK Spanish: learners' nativeness ratings | speaker_Spearman | 173 | 1331 | -0.018 [-0.169, 0.135] | -0.030 [-0.182, 0.121]; Δ +0.013, p 0.432 | -0.022 [-0.173, 0.132]; Δ +0.005, p 0.958 | 0.112 [-0.047, 0.264]; Δ -0.130, p 0.111 |

### Rows of the earlier tests that changed for Pronunciada (before = 1.1.0 as published on 25 November)

| test | metric | unit | before | now |
|---|---|---|---|---|
| speechocean762 test | Pearson | sound | 0.700 | 0.705 |
| speechocean762 test | Spearman | sound | 0.471 | 0.477 |
| speechocean762 test | Pearson | word | 0.640 | 0.672 |
| speechocean762 test | Spearman | word | 0.420 | 0.429 |
| speechocean762 test | Pearson | sentence total | 0.792 | 0.806 |
| speechocean762 test | Spearman | sentence total | 0.767 | 0.772 |
| speechocean762 test | Pearson | sentence accuracy | 0.778 | 0.794 |
| speechocean762 test | Spearman | sentence accuracy | 0.748 | 0.755 |
| speechocean762 test | Pearson | sentence fluency | 0.814 | 0.821 |
| speechocean762 test | Pearson | sentence prosodic | 0.805 | 0.810 |
| speechocean762 test | Spearman | sentence prosodic | 0.795 | 0.797 |
| L2-ARCTIC test | F1 | sound, own operating point | 0.109 | 0.106 |
| L2-ARCTIC test | AUC | sound | 0.712 | 0.763 |
| EpaDB test | F1 | sound, own operating point | 0.083 | 0.080 |
| EpaDB test | AUC | sound | 0.721 | 0.752 |
| OMPAL test (Mandarin, French L1) | AUC | word (character): any error | 0.790 | 0.789 |
| OMPAL test (Mandarin, French L1) | Pearson | sentence accuracy | 0.634 | 0.632 |
| OMPAL test (Mandarin, French L1) | Spearman | sentence accuracy | 0.638 | 0.637 |
| speechocean762 test: sentence total (experts) | C | en/speechocean762 | 0.855 | 0.859 |
| OMPAL test learners: teacher sentence accuracy | C | zh/ompal | 0.639 | 0.638 |
| Heroico USMA: native vs learner, prompt-matched | AUC | es/heroico | 0.669 | 0.749 |
| Heroico USMA: native vs learner, prompt-matched | speaker_AUC | es/heroico | 0.850 | 0.912 |
| Heroico: learners vs USMA + HEROICO natives, prompt-matched | AUC | es/heroico+heroico_natives | 0.618 | 0.692 |
| Heroico: learners vs USMA + HEROICO natives, prompt-matched | speaker_AUC | es/heroico+heroico_natives | 0.629 | 0.737 |
| Speech Accent Archive (<= 30 s): native vs learner, same paragraph | AUC | en/saa | 0.851 | 0.868 |
| Speech Accent Archive (<= 30 s): native vs learner, same paragraph | speaker_AUC | en/saa | 0.851 | 0.868 |
| Speech Accent Archive, all clips (ours only) | AUC | en/saa_all | 0.881 | 0.889 |
| Speech Accent Archive, all clips (ours only) | speaker_AUC | en/saa_all | 0.881 | 0.889 |
| LeaP de read stories: native vs learner, prompt-matched | AUC | de/leap | 0.728 | 0.907 |
| LeaP de read stories: native vs learner, prompt-matched | speaker_AUC | de/leap | 0.904 | 0.981 |
| LeaP de read stories: native vs learner, prompt-matched | macro_AUC | de/leap | 0.706 | 0.872 |
| LeaP de: items read exactly as printed | AUC | de/leap_exact | 0.691 | 0.893 |
| LeaP de: items read exactly as printed | speaker_AUC | de/leap_exact | 0.829 | 0.966 |
| LeaP de: items read exactly as printed | macro_AUC | de/leap_exact | 0.648 | 0.831 |
| LeaP de story B only | AUC | de/leap_storyB | 0.661 | 0.784 |
| LeaP de story B only | speaker_AUC | de/leap_storyB | 0.875 | 0.950 |
| LeaP de story B only | macro_AUC | de/leap_storyB | 0.662 | 0.783 |
| LeaP de story C only | AUC | de/leap_storyC | 0.756 | 0.959 |
| LeaP de story C only | speaker_AUC | de/leap_storyC | 0.880 | 1.000 |
| LeaP de story C only | macro_AUC | de/leap_storyC | 0.745 | 0.949 |
| LeaP de learners: superlearner vs other learners, prompt-matched | AUC | de/leap_superlearner | 0.767 | 0.909 |
| LeaP de learners: speaker mean score vs age of onset | speaker_Spearman | de/leap_onset | -0.481 | -0.534 |
| LeaP en read stories: native vs learner, prompt-matched | AUC | en/leap | 0.829 | 0.804 |
| LeaP en read stories: native vs learner, prompt-matched | speaker_AUC | en/leap | 0.918 | 0.891 |
| LeaP en read stories: native vs learner, prompt-matched | macro_AUC | en/leap | 0.844 | 0.817 |
| LeaP en: items read exactly as printed | AUC | en/leap_exact | 0.780 | 0.753 |
| LeaP en: items read exactly as printed | speaker_AUC | en/leap_exact | 0.880 | 0.859 |
| LeaP en: items read exactly as printed | macro_AUC | en/leap_exact | 0.791 | 0.775 |
| LeaP en learners: superlearner vs other learners, prompt-matched | AUC | en/leap_superlearner | 0.792 | 0.781 |
| LeaP en learners: speaker mean score vs age of onset | speaker_Spearman | en/leap_onset | -0.296 | -0.284 |
| LeaP de: later reading minus first reading, same sentences | speaker_mean_diff | de/leap_prepost | 0.003 | 0.013 |
| LeaP en: later reading minus first reading, same sentences | speaker_mean_diff | en/leap_prepost | 0.002 | -0.001 |
| speechocean762 test | C | sentence accuracy | 0.849 | 0.854 |
| OMPAL test (Mandarin, French L1) | C | sentence accuracy | 0.761 | 0.761 |

### Overall multilingual score (as published: six languages, without L3HK)

| compared with | languages | Pronunciada | other | Δ [95 % CI] | p |
|---|---|---|---|---|---|
| pronunciada-int8 | de, en, es, fr, it, zh | 0.831 | 0.828 | +0.003 [-0.003, +0.010] | 0.2818 |
| openpronounce-1.1.0 | de, en, es, fr, it | 0.845 | 0.674 | +0.171 [+0.138, +0.207] | 0.0002 |
| openpronounce-1.1.0-student | en | 0.854 | 0.828 | +0.026 [+0.017, +0.037] | 0.0002 |
| openpronounce-0.4.0 | de, en, es | 0.837 | 0.745 | +0.091 [+0.050, +0.136] | 0.0002 |
| azure | en, es, zh | 0.788 | 0.681 | +0.107 [+0.068, +0.150] | 0.0002 |
| lingolix | en, es | 0.802 | 0.682 | +0.119 [+0.056, +0.184] | 0.0002 |
| zipa-alone | de, en, es, fr, it, zh | 0.831 | 0.621 | +0.210 [+0.174, +0.239] | 0.0002 |

### Overall multilingual score as fixed before the first run (five languages, with L3HK, without L2FOC)

| compared with | languages | Pronunciada | other | Δ [95 % CI] | p |
|---|---|---|---|---|---|
| pronunciada-int8 | de, en, es, fr, zh | 0.719 | 0.717 | +0.003 [-0.003, +0.009] | 0.3644 |
| openpronounce-1.1.0 | de, en, es, fr | 0.709 | 0.665 | +0.044 [+0.020, +0.070] | 0.0006 |
| openpronounce-1.1.0-student | en | 0.854 | 0.828 | +0.026 [+0.017, +0.037] | 0.0002 |
| openpronounce-0.4.0 | de, en, es | 0.837 | 0.745 | +0.091 [+0.050, +0.136] | 0.0002 |
| azure | en, es, zh | 0.788 | 0.681 | +0.107 [+0.068, +0.150] | 0.0002 |
| lingolix | en, es | 0.802 | 0.682 | +0.119 [+0.057, +0.184] | 0.0010 |
| zipa-alone | de, en, es, fr, zh | 0.719 | 0.623 | +0.096 [+0.071, +0.117] | 0.0002 |

Per language (components, as fixed before the run):

- de: LeaP de read stories: native vs learner, prompt-matched (53 speakers, 742 items): pronunciada-fp32 0.907, pronunciada-int8 0.901, openpronounce-1.1.0 0.738, openpronounce-0.4.0 0.806, zipa-alone 0.509
- de: L3HK German: learners' nativeness ratings (156 speakers, 1625 items): pronunciada-fp32 0.534, pronunciada-int8 0.536, openpronounce-1.1.0 0.571, zipa-alone 0.594
- en: speechocean762 test (125 speakers, 2500 items): pronunciada-fp32 0.854, pronunciada-int8 0.851, openpronounce-1.1.0 0.820, openpronounce-1.1.0-student 0.828, openpronounce-0.4.0 0.793, zipa-alone 0.770, azure 0.795, lingolix 0.762
- es: Heroico USMA: native vs learner, prompt-matched (18 speakers, 450 items): pronunciada-fp32 0.749, pronunciada-int8 0.754, openpronounce-1.1.0 0.587, openpronounce-0.4.0 0.638, azure 0.581, lingolix 0.603, zipa-alone 0.590
- es: SPLLOC2 picture stories: native vs learner, same story (75 speakers, 4486 items): pronunciada-fp32 0.884, pronunciada-int8 0.883, openpronounce-1.1.0 0.742, zipa-alone 0.615
- es: L3HK Spanish: learners' nativeness ratings (173 speakers, 1331 items): pronunciada-fp32 0.493, pronunciada-int8 0.487, openpronounce-1.1.0 0.489, zipa-alone 0.539
- fr: L3HK French: learners' nativeness ratings (126 speakers, 946 items): pronunciada-fp32 0.553, pronunciada-int8 0.546, openpronounce-1.1.0 0.579, zipa-alone 0.594
- zh: OMPAL test (Mandarin, French L1) (18 speakers, 663 items): pronunciada-fp32 0.761, pronunciada-int8 0.760, zipa-alone 0.620, azure 0.666

## Added on 25 November 2026

- **TonePerfect** (API version 2, fallback off) measured by us on all 745 OMPAL test recordings, all 2,500
  speechocean762 test recordings (2,496 answered, 4 rejected as unassessable; its speechocean762 figures
  are computed on the 2,496) and the 600 Heroico / USMA recordings (598 answered; the 2 rejected count as
  failures, the lowest score, as for every other system). L2-ARCTIC, EpaDB and the Speech Accent Archive
  allow non-commercial use only and LeaP states no licence, so none of them was sent to TonePerfect or
  Lingolix. Tables: `tables/learner_benchmark_sample_toneperfect.json` and `_tables.md`. TonePerfect
  states that it used other OMPAL recordings during its development.
- **OpenPronounce 0.4.0**, the release that was current when Pronunciada 1.0.0 came out (17 November 2026),
  run on every set here with its default settings and the Piper reference voice
  (`bench/rivals/openpronounce_040.py`); size, memory and time in `learner_benchmark_cost/quiet/`.
- **A combined score**: the unweighted mean over languages of one concordance C per language (0.5 = chance,
  1 = perfect): English, the system's sentence accuracy score against the experts' sentence accuracy on
  speechocean762; Mandarin, the same against the teachers' mean accuracy on OMPAL (learners); Spanish and
  German, the primary native-against-learner tests of Heroico / USMA and LeaP. Each system is compared with
  Pronunciada (full model) on the languages both cover, with speakers resampled within language (10,000
  replicates, paired). The English part was chosen after the earlier summaries had been seen (they use the
  sentence total); those summaries are unchanged in section 4.

| compared with | languages | Pronunciada | other | difference [95 % CI] | p |
|---|---|---|---|---|---|
| Azure | English, Mandarin, Spanish | 0.760 | 0.681 | +0.079 [+0.047, +0.118] | < 0.001 |
| Lingolix | English, Spanish | 0.759 | 0.682 | +0.077 [-0.009, +0.150] | 0.08 |
| TonePerfect (English: 2,496 of 2,500 recordings) | English, Mandarin, Spanish | 0.760 | 0.693 | +0.067 [+0.018, +0.115] | 0.008 |
| Chivox (299 + 299 recordings) | English, Mandarin | 0.788 | 0.679 | +0.109 [+0.071, +0.144] | < 0.001 |
| OpenPronounce 1.1.0, default | English, Spanish, German | 0.749 | 0.715 | +0.034 [-0.026, +0.105] | 0.27 |
| OpenPronounce 1.1.0, distilled | English | 0.849 | 0.828 | +0.021 [+0.011, +0.032] | < 0.001 |
| OpenPronounce 0.4.0 | English, Spanish, German | 0.749 | 0.745 | +0.003 [-0.033, +0.045] | 0.83 |
| ZIPA alone | English, Mandarin, Spanish, German | 0.752 | 0.622 | +0.129 [+0.081, +0.167] | < 0.001 |

On English, Spanish and German together, every on-device system: Pronunciada int8 0.754,
Pronunciada full 0.749, OpenPronounce 1.1.0 default 0.715,
OpenPronounce 0.4.0 0.745, ZIPA alone 0.623.

Four constructions of the score were fixed and computed to see how much the result depends on them
(`bench/learnerbench/combined_variants.py`, `tables/learner_benchmark_combined_variants*.json`): as above;
languages weighted by their number of speakers; every level the judges scored (English sounds, words,
sentence accuracy, L2-ARCTIC and EpaDB; Mandarin characters and sentence accuracy); and both. Pronunciada
stays ahead of every commercial system in all four; the difference to TonePerfect is not significant in the
version with every level (p 0.09) and significant in the other three. Against OpenPronounce 1.1.0 the difference is not
significant in any of them, and in the two that include every level its distilled English model is ahead
by 0.005 (not significant).

![Score against size on disk for Pronunciada, OpenPronounce 1.1.0 (distilled and default) and ZIPA alone on four English tests, with Azure and Lingolix as cloud services.](../docs/assets/benchmark-accuracy-size.png)

![Model files on disk, peak memory and time per recording for Pronunciada int8, Pronunciada, OpenPronounce distilled and OpenPronounce default.](../docs/assets/benchmark-cost.png)

The same results as a page: <https://pronunciada.dev/benchmarks/>.

## 1. The suite

| set | lang | speakers | items | hours | label type | licence | what it can show | what it cannot show |
|---|---|---|---|---|---|---|---|---|
| speechocean762 test | en | 125 learners (Mandarin L1, many children) | 2,500 | 2.69 | expert scores (5 raters) for sounds, words, sentences | Apache-2.0 | agreement with experts at every level | other L1s; adults only partly |
| L2-ARCTIC test | en | 6 learners (6 L1s) | 900 | 0.88 | annotator-marked mispronounced sounds | CC BY-NC 4.0 (evaluation only) | sound-level error detection | only 6 speakers: wide intervals |
| EpaDB test | en | 20 learners (Spanish L1) | 1,263 | 1.10 | marked mispronounced sounds | sources disagree: CC BY-NC 4.0 or ODC-By 1.0 (evaluation only) | sound-level error detection | one L1 |
| Speech Accent Archive | en | 200 (100 natives, 100 learners, 59 L1s) | 200 paragraphs (153 of ≤ 30 s) | 1.51 | native vs learner | CC BY-NC-SA 4.0 | separation of natives from learners on one text | pronunciation quality as such; speaking rate also differs |
| LeaP English (new) | en | 50 (4 natives, 46 learners, 16 L1s) | 700 sentences | 0.79 | native vs learner; group codes; age of onset | no licence stated (evaluation only) | as above, on a story read aloud | 4 natives only |
| OMPAL test | zh | 21 (18 learners French L1, 3 natives) | 745 | 1.15 | teacher scores per sentence, teacher marks per character | CC BY 4.0 | agreement with teachers; tone and sound errors | one L1, 18 learners |
| Heroico / USMA | es | 48 (10 learners, 8 + 30 natives) | 600 | 0.37 | native vs learner, same prompts | OpenSLR says Apache-2.0, LDC says its user agreement (evaluation only) | separation on the same short prompts | 10 learners; recording conditions differ |
| LeaP German (new) | de | 53 (7 natives, 46 learners, 18 L1s) | 742 sentences | 0.87 | native vs learner; group codes; age of onset | no licence stated (evaluation only) | separation on the same stories | 7 natives; no expert scores |

The round-19 suite (speechocean762, Speech Accent Archive, OMPAL test half, Heroico / USMA) is unchanged
(`suite_test.jsonl` is byte-identical); `suite4_test.jsonl` adds LeaP. L2-ARCTIC and EpaDB are the
scoreboard's held-out test splits. Secondary only: 405 later readings of 28 LeaP learners (after a stay
abroad or a prosody course), `prepost.jsonl`.

### German: how LeaP was built

Source: the LeaP corpus (Learning Prosody in a Foreign Language, Universität Bielefeld 2001-2003),
direct download from SourceForge (`LeaP corpus - German.zip`, 1,518,787,812 bytes, sha256
e336a8aa…118999; `LeaP corpus - English.zip`, sha256 6ea8a4b4…62e96d as published; manual sha256
0428f37d…676eb6). **The corpus states no licence anywhere** (SourceForge page and manual). It is used
here for evaluation only; no audio, text, annotation or per-recording output from it is committed or
redistributed, and the story texts are read from the manual at build time. Builder:
`bench/learners/leap.py`.

- Read speech only: German stories B and C, English story A, with the text printed in the manual's
  appendix. Retellings, interviews and nonsense word lists are not used.
- Cut into sentences mechanically, with no manual edits: the story text is split at sentence-final
  punctuation (pieces under 4 words joined to the next); the corpus' own word tier (Praat TextGrid) is
  aligned to the story words by edit distance; an item runs from the first to the last word of the
  sentence, widened by up to 0.15 s but never past the midpoint of the gap to the neighbouring word.
  The item text is the sentence as printed.
- Exclusions (counted): German 114 sentence items whose first or last word is missing from the word
  tier, and one partial reading (one learner's first recording covers less than half of the story;
  that speaker's next reading is used); English 145 items for the same edge-word reason and 5 with
  more read deviations than half the sentence. Of 69 German read recordings, 68 are used; all 65 English read recordings in the archive are used.
- Test selection (seed 23): one reading per speaker (natives, then very advanced learners, then the
  first reading of the others); up to 14 sentences per speaker, rotated so that every sentence is read
  by several natives and several learners. German: 742 items, 42 prompts, 53 speakers (story B: 4
  natives, 10 learners; story C: 3 natives, 36 learners). English: 700 items, 22 prompts, 50 speakers.
- Metadata: the corpus gives no proficiency rating and no self-rating. It gives group codes (native;
  "superlearner" = very advanced learner; before / after a stay abroad; before / after a prosody
  course) and age of onset. These feed only the pre-declared secondary analysis.
- Outcome: the German read-aloud part is usable, but small on the native side (7 natives, split over two
  stories). The English learner readings were equally usable and form a second English
  native-vs-learner set (4 natives).

## 2. Systems

| system | category | version | licence (code / weights) | parameters | weights on disk | en | zh | es | de | levels given |
|---|---|---|---|---|---|---|---|---|---|---|
| Pronunciada fp32 (default) | open assessment system | 1.1.0 (scored at `main` fce7918; outputs identical in the release) | Apache-2.0 / ZIPA CC BY 4.0 | about 67 M | 297 MB | yes | yes | yes | yes | sound, word, sentence |
| Pronunciada int8 | open assessment system | same, shipped int8 backbone | same | about 67 M | 107 MB | yes | yes | yes | yes | sound, word, sentence |
| OpenPronounce 1.1.0, default | open assessment system | 1.1.0 (latest release, PyPI wheel) | AGPL-3.0 / Apache-2.0 models | 631 M (English: phone + word recognizer) | 2,603 MB (English) | yes | not supported | yes (experimental) | yes (experimental) | sound, word, sentence |
| OpenPronounce 1.1.0, distilled English phone model | open assessment system | 1.1.0 + `wav2vec2-base-phones-en` @ 2e12ec2 | AGPL-3.0 / AGPL-3.0 | 95 M | 396 MB | yes | not supported | not supported | not supported | sound, word, sentence |
| Azure Pronunciation Assessment | commercial, cached responses | REST, westus, Nov 2026 | commercial | – | cloud | yes | yes | yes | not run | sound, word, sentence |
| Lingolix | commercial, cached responses | model 2026-11 | commercial | – | cloud | yes (speechocean762) | not supported | yes (Heroico, 2026-11-23) | not run | syllable, word, sentence |
| Chivox | commercial, 299-item samples | engines eng.snt.G4.N1.0.13, chn.snt.G4.A2.0.8 | commercial | – | cloud | sample | sample | not run | not run | word, sentence (no sounds in English) |
| Pronunciada, on-device model (73 MB, candidate) | open assessment system, **candidate, not released** | `main` with `PRONUNCIADA_BACKBONE` = nb8-sym-b128 (fp32 backbone, 8-bit weights, fp32 compute; 73,442,981 bytes, sha1 d6987da1…) | as fp32 | about 67 M | 110 MB (73.4 MB backbone) | yes | yes | yes | yes | sound, word, sentence |
| ZIPA alone (reference) | reference phone model | zipa-small-crctc-500k fp32, recipe `bench/eval_zipa_baseline.py` "gop" | CC BY 4.0 | 64 M | 260 MB | scored | scored | scored | scored | sound, word, sentence (recipe) |

What each system was given: the recording and the prompt text; each system's own text front end made
the phones, except ZIPA alone, which uses Pronunciada's canonical phones as its recipe prescribes.
Scores used at each level (fixed from the documentation before results were looked at; details in
`results/tables/learner_benchmark_systems.json`):
- Pronunciada: sound = the sound model's 0-2 output (Pearson), 1 − `PhoneResult.prob` (detection);
  word = word output; sentence = `scores` total / accuracy / fluency / prosodic; the suite's sentence
  score is `scores["total"]`; OMPAL characters = min `WordResult.prob`.
- OpenPronounce: sound = 100 (1 − p) of its phone model for the expected sound, aligned to the
  reference sounds; word = 100 (1 − p) of its word model; sentence = `score` and its sub-scores. Run
  offline (Piper reference voice instead of the online gTTS default; it feeds only the pre-1.0
  formula score, which is not used). Its own venv; never imported into Pronunciada's.
- Azure: phoneme / word AccuracyScore; PronScore (suite) and the sentence aspects (speechocean762);
  AccuracyScore (OMPAL). Lingolix: word accuracy; utterance `overall`. Chivox: as mapped in
  `results/chivox_harness.md`.
- ZIPA alone: mean log-posterior of each canonical phone over its CTC-aligned frames; word = mean of
  its sounds; sentence = mean of all sounds, used for every sentence-level test.

Reuse and checks. OpenPronounce's speechocean762, L2-ARCTIC and EpaDB outputs are the round-19 runs
(same release, same model revisions ae45363 / bdeaacd / 2e12ec2); 40 of them were re-run here in a
newly built venv and matched to the last digit on every score, sub-score, word and sound probability.
L2-ARCTIC / EpaDB default-mode rows use the `--fast` outputs, which round 19 found identical to default
mode on 5,200 records (10 of the re-runs above confirm it again). The learner corpora (Speech Accent
Archive, Heroico, LeaP) were scored here: 3,748 records, 0 failures. Pronunciada fp32 and int8 were
re-scored on all 8,055 items with `main` (package fingerprint 6b418b1526ff946d), so its numbers differ
from round 19's 1.0.2 cache on several rows. ZIPA alone reproduces its published README figures
exactly (speechocean762 sound 0.434, word 0.394, sentence accuracy 0.583; L2-ARCTIC 0.659; EpaDB 0.638;
OMPAL 0.602). Azure and OpenPronounce reproduce their round-19 / scoreboard figures exactly. Failures:
none for any system on any item.

## 3. Results

Statistics for every row: 95 % percentile intervals from 10,000 bootstrap resamples of speakers; every
difference Δ = Pronunciada fp32 minus the other system, paired on the same resamples, two-sided p. "–"
= no number (reason in the generated tables). Higher is better in every row.

### English: speechocean762 test (expert scores, 125 speakers)

| level (Pearson unless noted) | n | Pronunciada fp32 | int8 | OpenPronounce | OP student | Azure | Lingolix | ZIPA alone |
|---|---|---|---|---|---|---|---|---|
| sound | 47,369 | **0.700** [0.631, 0.746] | 0.699 | 0.534 (Δ +0.165, p < 0.001) | 0.563 (+0.137, < 0.001) | 0.538 (+0.162, < 0.001) | – (no sound level) | 0.434 (+0.265, < 0.001) |
| sound, Spearman | 47,369 | 0.471 [0.439, 0.505] | 0.469 | 0.482 (−0.011, p 0.029) | **0.496** (−0.025, < 0.001) | 0.339 (+0.132, < 0.001) | – | 0.309 (+0.163, < 0.001) |
| word | 15,967 | **0.640** [0.562, 0.696] | 0.639 | 0.569 (+0.071, < 0.001) | 0.609 (+0.031, 0.019) | 0.589 (+0.050, 0.009) | 0.490 (+0.149, < 0.001) | 0.394 (+0.246, < 0.001) |
| word, Spearman | 15,967 | 0.420 [0.366, 0.471] | 0.420 | 0.387 (+0.033, < 0.001) | 0.397 (+0.023, < 0.001) | 0.417 (+0.003, 0.52) | **0.443** (−0.023, 0.006) | 0.350 (+0.070, < 0.001) |
| sentence total | 2,500 | 0.792 [0.742, 0.832] | 0.789 | 0.790 (+0.001, 0.86) | **0.802** (−0.010, 0.74) | 0.796 (−0.004, 0.93) | 0.668 (+0.123, < 0.001) | 0.614 (+0.177, < 0.001) |
| sentence total, Spearman | 2,500 | **0.767** [0.712, 0.809] | 0.764 | 0.727 (+0.040, < 0.001) | 0.730 (+0.037, < 0.001) | 0.762 (+0.004, 0.61) | 0.640 (+0.127, < 0.001) | 0.619 (+0.148, < 0.001) |
| sentence accuracy | 2,500 | **0.778** [0.724, 0.818] | 0.774 | 0.744 (+0.034, 0.006) | 0.766 (+0.012, 0.25) | 0.673 (+0.104, < 0.001) | 0.573 (+0.205, < 0.001) | 0.583 (+0.195, < 0.001) |
| sentence fluency | 2,500 | 0.814 [0.753, 0.864] | 0.814 | 0.827 (−0.012, 0.81) | **0.837** (−0.023, 0.60) | 0.708 (+0.106, 0.004) | – | 0.562 (+0.253, < 0.001) |
| sentence prosody | 2,500 | 0.805 [0.746, 0.852] | 0.805 | 0.808 (−0.003, 0.98) | 0.821 (−0.016, 0.72) | **0.827** (−0.022, 0.48) | – | 0.588 (+0.217, < 0.001) |
| sentence total, concordance C | 2,500 | 0.855 [0.833, 0.872] | 0.854 | 0.835 (+0.020, 0.001) | 0.837 (+0.018, < 0.001) | 0.855 (−0.000, 0.99) | 0.786 (+0.069, < 0.001) | 0.772 (+0.083, < 0.001) |

Spearman rows of fluency and prosody: Pronunciada ahead of both OpenPronounce rows (+0.032 to +0.046, all
p ≤ 0.002), level with Azure on prosody (+0.013, p 0.22), ahead of Azure on fluency (+0.195). Pronunciada
int8 is within 0.004 of fp32 on every row here.

### English: marked mispronounced sounds (L2-ARCTIC test, EpaDB test)

| test | n sounds (marked) | Pronunciada fp32 | int8 | OpenPronounce | OP student | Azure | ZIPA alone |
|---|---|---|---|---|---|---|---|
| L2-ARCTIC, AUC (6 speakers) | 29,760 (4,114 marked) | 0.712 [0.651, 0.758] | 0.711 | 0.743 (Δ −0.031, p < 0.001) | **0.753** (−0.040, < 0.001) | 0.631 (+0.081, < 0.001) | 0.659 (+0.054, < 0.001) |
| EpaDB, AUC (20 speakers) | 20,665 (4,131 marked) | 0.721 [0.706, 0.735] | 0.717 | **0.741** (−0.019, 0.001) | 0.739 (−0.018, < 0.001) | 0.587 (+0.135, < 0.001) | 0.638 (+0.083, < 0.001) |
| L2-ARCTIC, F1 at the system's own decision | | 0.109 [0.022, 0.201] | 0.110 | – | – | – | – |
| EpaDB, F1 at the system's own decision | | 0.083 [0.052, 0.112] | 0.086 | – | – | – | – |

F1: only Pronunciada outputs a per-sound decision (a sound is flagged when its probability of being
acceptable is below 0.5 at default strictness). At that point it flags few sounds, hence the low F1;
OpenPronounce flags words, not sounds, and Azure gives scores only. Lingolix: no cached responses.

### Mandarin: OMPAL test (teacher scores and marks)

| test | n | Pronunciada fp32 | int8 | Azure | ZIPA alone |
|---|---|---|---|---|---|
| character with any error, AUC (21 speakers) | 8,156 | **0.790** [0.747, 0.837] | 0.788 | 0.704 (Δ +0.086, p < 0.001) | 0.602 (+0.188, < 0.001) |
| sentence accuracy, Pearson (18 learners) | 663 | **0.634** [0.456, 0.743] | 0.635 | 0.363 (+0.272, < 0.001) | 0.302 (+0.333, < 0.001) |
| sentence accuracy, Spearman | 663 | **0.638** | 0.639 | 0.424 (+0.214, < 0.001) | 0.308 (+0.330, < 0.001) |
| sentence total vs teacher accuracy, C (LS metric) | 663 | **0.639** [0.569, 0.688] | 0.641 | 0.573 (+0.066, < 0.001) | 0.620 (+0.019, 0.57) |
| native vs learner, prompt-matched AUC (3 natives) | 745 | **0.967** | 0.953 | 0.953 (+0.014, 0.61) | 0.786 (+0.181, 0.001) |

OpenPronounce, its student, and Lingolix do not support Mandarin. The −duration baseline on the native
vs learner row reaches 0.970: with 3 natives this row says little.

### Spanish: Heroico / USMA (native vs learner, same prompts)

| test | n | Pronunciada fp32 | int8 | OpenPronounce | Azure | Lingolix (measured by us, 2026-11-23) | ZIPA alone | −duration |
|---|---|---|---|---|---|---|---|---|
| USMA, prompt-matched AUC (primary; 8 natives, 10 learners) | 450 | **0.669** [0.503, 0.815] | 0.683 | 0.587 (Δ +0.082, p 0.35) | 0.581 (+0.088, 0.065) | 0.603 (+0.066, 0.41) | 0.590 (+0.079, 0.26) | 0.386 |
| USMA, speaker-level AUC | 18 | 0.850 [0.600, 1.000] | 0.838 | 0.613 (+0.237, 0.020) | 0.575 (+0.275, 0.029) | **0.863** (−0.013, 1.00) | 0.787 (+0.062, 0.70) | |
| + 30 HEROICO natives, AUC | 600 | 0.618 [0.490, 0.736] | **0.630** | 0.603 (+0.016, 0.87) | 0.542 (+0.077, 0.063) | 0.541 (+0.078, 0.19) | 0.572 (+0.046, 0.38) | 0.420 |
| + 30 HEROICO natives, speaker-level AUC | 48 | 0.629 | **0.642** | 0.637 (−0.008, 0.90) | 0.437 (+0.192, 0.018) | 0.539 (+0.089, 0.22) | 0.624 (+0.005, 0.95) | |

Lingolix on Heroico: 0.603 and 0.541 on the two AUC rows, the same as the coordinator's check;
Pronunciada 0.669 / 0.618 and Azure 0.581 / 0.542 agree as well. None of the item-level differences is
significant; 10 learners and 8 natives give wide intervals.

### German: LeaP (native vs learner, same stories; new)

| test | n | Pronunciada fp32 | int8 | OpenPronounce | ZIPA alone | −duration |
|---|---|---|---|---|---|---|
| prompt-matched AUC (primary; 7 natives, 46 learners) | 742 | 0.728 [0.619, 0.825] | 0.733 | **0.738** (Δ −0.010, p 0.84) | 0.509 (+0.218, 0.009) | 0.706 |
| per-prompt (macro) AUC | 742 | 0.706 [0.620, 0.788] | **0.721** | 0.695 (+0.011, 0.66) | 0.504 (+0.203, 0.005) | |
| speaker-level AUC | 53 | 0.904 [0.787, 0.990] | **0.907** | 0.848 (+0.056, 0.55) | 0.708 (+0.196, 0.039) | |
| items read exactly as printed, AUC | 591 | 0.691 | 0.699 | **0.713** (−0.022, 0.72) | 0.521 (+0.169, 0.022) | 0.662 |
| story B only (4 natives, 10 learners, 8 of them very advanced) | 196 | 0.661 | 0.705 | 0.578 (+0.084, 0.32) | 0.563 | **0.869** |
| story C only (3 natives, 36 learners) | 546 | 0.756 | 0.744 | **0.805** (−0.050, 0.29) | 0.487 | 0.637 |

Azure, Lingolix and Chivox: not run on German (no cached responses). The OpenPronounce student model is
English only. On story B, where almost every learner is a "very advanced" learner, reading time alone
separates the groups better than any system.

### English: Speech Accent Archive and LeaP English (native vs learner)

| test | n | Pronunciada fp32 | int8 | OpenPronounce | OP student | Azure | ZIPA alone | −duration |
|---|---|---|---|---|---|---|---|---|
| Speech Accent Archive, ≤ 30 s, AUC (94 / 59) | 153 | 0.851 [0.787, 0.906] | **0.877** | 0.732 (Δ +0.119, p 0.001) | 0.769 (+0.082, 0.004) | 0.750 (+0.101, 0.002) | 0.824 (+0.027, 0.45) | 0.698 |
| Speech Accent Archive, all 200, AUC | 200 | 0.881 | **0.895** | 0.810 (+0.071, 0.001) | 0.831 (+0.050, 0.006) | – (47 clips over Azure's 30 s limit) | 0.830 (+0.051, 0.055) | 0.786 |
| LeaP English, prompt-matched AUC (4 / 46) | 700 | 0.829 [0.714, 0.905] | **0.831** | 0.714 (+0.115, 0.037) | 0.696 (+0.133, 0.003) | not run | 0.604 (+0.225, < 0.001) | 0.810 |
| LeaP English, per-prompt AUC | 700 | **0.844** | 0.844 | 0.740 (+0.104, 0.032) | 0.722 (+0.122, 0.002) | not run | 0.604 (+0.240, < 0.001) | |
| LeaP English, speaker-level AUC | 50 | **0.918** | 0.918 | 0.870 (+0.049, 0.58) | 0.815 (+0.103, 0.21) | not run | 0.636 (+0.283, 0.037) | |
| LeaP English, exact readings, AUC | 497 | **0.780** | 0.778 | 0.647 (+0.133, 0.043) | 0.657 (+0.123, 0.074) | not run | 0.603 (+0.177, 0.011) | 0.779 |

Compared with round 19 (Pronunciada 1.0.2 cache: 0.678 on the ≤ 30 s set), the current `main` scores
separate the Speech Accent Archive groups much better (0.851) and now beat duration alone (0.698).
LeaP English still sits close to duration alone (0.829 against 0.810).

### Pre-declared secondary: proficiency signals in LeaP

| test | n | Pronunciada fp32 | OpenPronounce | OP student | ZIPA alone |
|---|---|---|---|---|---|
| de: very advanced learners vs other learners, prompt-matched AUC (expected > 0.5) | 644 | **0.767** [0.675, 0.848] | 0.522 (Δ +0.244, p 0.001) | – | 0.593 (+0.174, 0.042) |
| de: learner mean score vs age of onset, Spearman (expected < 0) | 46 | **−0.481** [−0.718, −0.165] | −0.295 [−0.588, +0.044] | – | −0.426 |
| en: very advanced vs other learners, AUC | 644 | **0.792** [0.673, 0.903] | 0.705 (+0.087, 0.094) | 0.684 (+0.108, 0.003) | 0.543 (+0.248, < 0.001) |
| en: learner mean score vs age of onset, Spearman | 46 | **−0.296** [−0.579, +0.023] | −0.151 | −0.257 | +0.134 |
| de: later reading minus first reading, same sentences (15 speakers) | 204 | +0.003 [−0.004, +0.011] (0-1 scale) | +1.26 [+0.42, +2.07] (0-100 scale) | – | +0.008 |
| en: later minus first (13 speakers) | 201 | +0.002 [−0.002, +0.006] | −0.01 [−1.04, +1.03] | +0.20 [−0.51, +0.98] | −0.019 |

The later-minus-first rows have no expected sign (the courses taught prosody) and the systems use
different scales, so their Δ is not meaningful; Pronunciada sees no change, OpenPronounce default a
small rise in German.

### Sample table: Chivox (measured by us on a 299-recording sample per language, free pilot)

Chivox was measured on 299 speechocean762 test recordings (125 speakers) and 299 OMPAL test recordings
(21 speakers), a seeded, speaker-balanced pilot, on 2026-11-23. Three facts the reader needs: Chivox's
endpoint accepts only MP3, so it received 64 kbit/s MP3 while every other system scored the original
audio; its English sentence engine returns no sound-level scores, so that cell is "—"; settings were the
documented defaults. Every system below is compared on exactly those items; these rows are not mixed
into the full-set tables above.

| test (sample) | n | Pronunciada fp32 | int8 | OpenPronounce | OP student | Azure | Lingolix | ZIPA alone | Chivox |
|---|---|---|---|---|---|---|---|---|---|
| en sound, Pearson | 5,679 | **0.689** | 0.692 | 0.533 | 0.552 | 0.512 | – | 0.427 | — |
| en word, Pearson | 1,909 | **0.603** | 0.595 | 0.581 | 0.564 | 0.566 | 0.477 | 0.393 | 0.517 (Δ +0.086, p 0.036) |
| en sentence total, Pearson | 299 | 0.789 | 0.780 | 0.779 | 0.767 | **0.802** (−0.013, 0.68) | 0.695 | 0.622 | 0.644 (+0.145, < 0.001) |
| en sentence accuracy | 299 | **0.772** | 0.762 | 0.715 | 0.733 | 0.672 | 0.642 | 0.602 | 0.529 (+0.243, < 0.001) |
| en sentence fluency | 299 | **0.850** | 0.847 | 0.792 | 0.841 | 0.706 | – | 0.571 | 0.647 (+0.203, < 0.001) |
| en sentence prosody | 299 | 0.832 | 0.828 | 0.789 | 0.820 | **0.840** (−0.009, 0.67) | – | 0.599 | 0.492 (+0.339, < 0.001) |
| zh character, any error, AUC | 3,022 | **0.805** | 0.802 | – | – | 0.695 | – | 0.604 | 0.690 (+0.114, < 0.001) |
| zh character, consonant or vowel error, AUC | 3,022 | 0.812 | 0.822 | – | – | 0.773 | – | 0.809 | **0.828** (−0.016, 0.55) |
| zh character, tone-only error, AUC | 3,022 | **0.803** | 0.798 | – | – | 0.678 | – | 0.561 | 0.660 (+0.143, < 0.001) |
| zh sentence accuracy, Pearson (learners) | 257 | **0.589** | 0.588 | – | – | 0.214 | – | 0.226 | 0.391 (+0.199, 0.003) |
| zh sentence fluency, Pearson (learners) | 257 | 0.558 | 0.565 | – | – | 0.243 | – | 0.142 | **0.620** (−0.062, 0.28) |

Chivox's own figures agree with the pilot report (`results/chivox_live.md`). That report's Pronunciada
column (English total 0.753, accuracy 0.733, words 0.570) comes from the round-19 1.0.2 cache; the
column here is the current `main` run (0.789, 0.772, 0.603). Mandarin figures agree within 0.003.

### Pronunciada, on-device model (73 MB, candidate) against fp32

The candidate backbone `nb8-sym-b128` (not released) was run on all 8,055 items with everything else
unchanged. It appears in every generated table (`results/tables/learner_benchmark_tables.md`). Against
fp32, paired on the same speaker resamples:

| test (metric) | fp32 | candidate | Δ (fp32 − candidate) |
|---|---|---|---|
| speechocean762 sound / word / sentence total (Pearson) | 0.700 / 0.640 / 0.792 | 0.701 / 0.641 / 0.793 | −0.001 / −0.001 / −0.001 (p 0.29 / 0.25 / 0.13) |
| speechocean762 sentence accuracy / fluency / prosody | 0.778 / 0.814 / 0.805 | 0.778 / 0.815 / 0.806 | all within 0.001, p ≥ 0.29 |
| speechocean762 sentence total, C | 0.855 | 0.856 | −0.001 (p 0.008) |
| L2-ARCTIC / EpaDB marked sounds (AUC) | 0.712 / 0.721 | 0.712 / 0.722 | +0.000 (p 0.58) / −0.001 (p < 0.001) |
| OMPAL character any error (AUC) / sentence accuracy (Pearson) | 0.790 / 0.634 | 0.790 / 0.634 | +0.000 / +0.000 |
| Heroico USMA AUC | 0.669 | 0.672 | −0.004 (p 0.73) |
| Speech Accent Archive ≤ 30 s AUC | 0.851 | 0.853 | −0.002 (p 0.60) |
| LeaP German AUC / LeaP English AUC | 0.728 / 0.829 | 0.728 / 0.827 | +0.000 (p 1.00) / +0.002 (p 0.74) |
| LS4 / LS-NL4 | 0.723 / 0.804 | 0.723 / 0.805 | −0.001 (p 0.72) / −0.001 (p 0.67) |

The largest difference on any row is on LeaP German story B speaker level (14 speakers: 0.875 against
0.925, p 0.65). The only significant differences are of 0.001 to 0.003: the candidate is higher on
speechocean762 C and Spearman total and on EpaDB, lower on the Chivox-sample OMPAL sentence accuracy
(0.586 against 0.589, p 0.002). On these learner tests the 73 MB candidate scores as fp32 does.

## 4. Summaries (pre-registered formula, extended to four languages)

LS = unweighted mean over languages of the primary concordance: en speechocean762 (C vs expert total),
zh OMPAL (C vs teacher accuracy), es Heroico USMA (prompt-matched AUC), de LeaP German (prompt-matched
AUC). LS-NL = the same with each language's native-vs-learner AUC (en Speech Accent Archive ≤ 30 s).
Speakers resampled within each language. A system that does not support or was not run on a language
gets no four-language summary; it is compared on the languages it covers.

| summary | languages | speakers | items | Pronunciada fp32 | int8 | other system | Δ (fp32 − other) |
|---|---|---|---|---|---|---|---|
| **LS4** | en, zh, es, de | 214 | 4,355 | **0.723** [0.668, 0.769] | 0.727 [0.670, 0.777] | ZIPA alone 0.623 [0.586, 0.658] | +0.100 [+0.050, +0.141], p 0.001 |
| LS-NL4 | en, zh, es, de | 245 | 2,090 | **0.804** [0.750, 0.851] | 0.811 | ZIPA alone 0.677 | +0.126 [+0.066, +0.179], p < 0.001 |
| LS (round-19 languages) | en, zh, es | 161 | 3,613 | **0.721** [0.659, 0.773] | 0.726 | Azure 0.670 [0.616, 0.717] | +0.051 [+0.018, +0.086], p 0.003 |
| LS-NL (round-19 languages) | en, zh, es | 192 | 1,348 | **0.829** | 0.838 | Azure 0.761 | +0.068 [+0.025, +0.113], p 0.004 |
| LS, OpenPronounce's languages | en, es, de | 196 | 3,692 | **0.750** [0.684, 0.808] | 0.756 | OpenPronounce 0.720 [0.616, 0.805] | +0.031 [−0.029, +0.100], p 0.33 |
| LS-NL, OpenPronounce's languages | en, es, de | 224 | 1,345 | **0.749** | 0.764 | OpenPronounce 0.685 | +0.064 [−0.000, +0.138], p 0.053 |

int8 against fp32: LS4 −0.005 [−0.021, +0.008] (p 0.44), LS-NL4 −0.008 (p 0.34) in int8's favour, not
significant. The on-device candidate: LS4 0.723 [0.670, 0.770], LS-NL4 0.805, Δ −0.001 on both (p 0.72,
0.67). No LS4 exists for any other system: OpenPronounce does not support Mandarin, Azure has no
German responses, Lingolix supports neither Mandarin nor was run on German or Speech Accent Archive.

## 5. Cost on the same machine

`python -m bench.ondevice`, fresh process per run, CPU only, first 200 speechocean762 test clips (mean
3.4 s), audio decoding inside the timed call; Apple M3 Pro. The Pronunciada int8 and fp32 rows and the
OpenPronounce student row were measured back to back between 17:26 and 17:31 on 23 Nov with the code
that merges this benchmark, the optimization work and the one-backbone-file cache layout (one file per
precision on disk), at a 1-minute load average of 2.5 to 4.2 (the machine is shared; the load column
gives the value before and after each run, both thread counts); files in
`results/tables/learner_benchmark_cost/quiet/`. The candidate and OpenPronounce default rows come from
the earlier pass at 15:08-15:17 (load 1.8 to 3.9, `main` fce7918; `rerun/` and `nb8-sym-b128/`), where
int8 and fp32 gave 0.040 / 0.064 s and 0.049 / 0.097 s. A first pass at 14:31-14:47, under a load of 9
to 40, gave slower figures in the same order; it is kept in the files at the top level of
`results/tables/learner_benchmark_cost/`. Peak memory is that of the 4-thread run.

| system | parameters | weights on disk | peak memory (fresh process) | median s / clip, 4 threads | median s / clip, 1 thread | load avg |
|---|---|---|---|---|---|---|
| Pronunciada int8 | about 67 M | 107 MB (70.7 MB backbone) | 334 MB | **0.041** | **0.065** | 3.1-3.6 |
| Pronunciada fp32 | about 67 M | 297 MB (260.3 MB backbone) | 509 MB | 0.052 | 0.098 | 3.3-4.2 |
| Pronunciada, on-device model (73 MB, candidate) | about 67 M | 110 MB (73.4 MB backbone) | 337 MB | 0.058 | 0.133 | 2.8-3.9 |
| OpenPronounce student | 95 M | 396 MB | 1,430 MB | 0.131 | 0.156 | 2.5-3.0 |
| OpenPronounce default (English) | 631 M | 2,603 MB | 3,880 MB | 0.707 | 0.860 | 1.8-2.1 |
| ZIPA alone | 64 M | 260 MB | – | – | – | – |
| Azure, Lingolix, Chivox | – | cloud | – | – | – | – |

The candidate is smaller on disk and in memory than fp32 but slower per clip on this machine (0.058
against 0.049 s at 4 threads, 0.133 against 0.097 at 1 thread, same pass); int8 is the fastest at both
thread counts. OpenPronounce student takes 3.2 times as long as int8 per clip at 4 threads (0.131
against 0.041 s) and 2.4 times at 1 thread (0.156 against 0.065 s), in the same window.

ZIPA alone shares Pronunciada's backbone file; its size and speed are the backbone's (its run is the
backbone's forward pass plus a CTC alignment) and it was not timed separately. OpenPronounce default
mode for Spanish or German loads a third 1.26 GB recognizer, not measured. Weights: Pronunciada = the
ZIPA-small ONNX file + its package data; OpenPronounce = the checkpoints it loads + its package models
(+ the 63 MB Piper voice in default mode).

## 6. Where Pronunciada is behind

Every row where another system's point value is above Pronunciada fp32's, with the gap (Δ = fp32 − other).
Significant (p < 0.05):
- speechocean762 sound, Spearman: OpenPronounce 0.482 vs 0.471 (Δ −0.011, p 0.029); student 0.496
  (−0.025, p < 0.001). By Pearson Pronunciada is ahead of both (+0.165, +0.137).
- speechocean762 word, Spearman: Lingolix 0.443 vs 0.420 (−0.023, p 0.006). By Pearson Pronunciada is
  ahead (+0.149).
- L2-ARCTIC marked sounds, AUC: OpenPronounce 0.743 vs 0.712 (−0.031, p < 0.001); student 0.753
  (−0.040, p < 0.001).
- EpaDB marked sounds, AUC: OpenPronounce 0.741 vs 0.721 (−0.019, p 0.001); student 0.739 (−0.018,
  p < 0.001).
- Chivox sample, speechocean762 sound Spearman: OpenPronounce 0.474 vs 0.455 (−0.020, p 0.048); student
  0.481 (−0.026, p 0.004).
- Pronunciada int8 above fp32: Speech Accent Archive ≤ 30 s 0.877 vs 0.851 (−0.026, p 0.033).
- Pronunciada on-device candidate above fp32 by 0.001: speechocean762 C (p 0.008) and Spearman total
  (p 0.018), EpaDB AUC (p < 0.001).

Not significant:
- speechocean762 sentence total: student 0.802 (−0.010), Azure 0.796 (−0.004); C: Azure equal (0.855).
  Fluency: OpenPronounce 0.827 (−0.012), student 0.837 (−0.023). Prosody: OpenPronounce 0.808 (−0.003),
  student 0.821 (−0.016), Azure 0.827 (−0.022).
- Heroico USMA speaker-level AUC: Lingolix 0.863 vs 0.850 (−0.013). Heroico + HEROICO natives speaker
  level: OpenPronounce 0.637 vs 0.629 (−0.008).
- LeaP German primary AUC: OpenPronounce 0.738 vs 0.728 (−0.010, p 0.84); exact readings 0.713 vs 0.691
  (−0.022); macro on exact readings 0.667 vs 0.648 (−0.019); story C 0.805 vs 0.756 (−0.050, p 0.29),
  speaker level 0.981 vs 0.880 (−0.102, p 0.18), macro 0.810 vs 0.745 (−0.065).
- Chivox sample: Azure sentence total 0.802 vs 0.789 (−0.013) and prosody 0.840 vs 0.832 (−0.009);
  Lingolix word Spearman 0.431 vs 0.404 (−0.027); Chivox Mandarin consonant / vowel errors 0.828 vs 0.812
  (−0.016) and Mandarin sentence fluency 0.620 vs 0.558 (−0.062).
- int8 above fp32 by small margins on several native-vs-learner rows (Heroico, LeaP, Speech Accent
  Archive all clips, p ≥ 0.054).

Behind a trivial cue: on LeaP German story B (very advanced learners) and on OMPAL natives vs learners,
reading time alone separates the groups better than every system (0.869 against 0.661; 0.970 against
0.967); on LeaP English it is close (0.810 against 0.829).

Low absolute figure: Pronunciada's own per-sound decision has F1 0.109 (L2-ARCTIC) and 0.083 (EpaDB);
no other system offers a per-sound decision to compare with.

## 7. What this does not show

- **Label types differ by language.** Expert or teacher scores exist only for English (speechocean762)
  and Mandarin (OMPAL); marked sound errors only for English (L2-ARCTIC, EpaDB). Spanish and German have
  native-vs-learner labels only, which reward anything that differs between the groups (speaking rate,
  recording session) and treat every learner sentence as worse than every native one.
- **Speaker counts are small**: L2-ARCTIC 6, EpaDB 20, OMPAL 18 learners and 3 natives, Heroico 10
  learners and 8 natives, LeaP German 7 natives, LeaP English 4 natives. Intervals are wide; one speaker
  can move a native-vs-learner AUC by several points.
- **No learner data at all** for Japanese, Korean, Russian, Portuguese, French or Italian (the
  candidates need an account, a licence request or are closed; results/round19_learners.md). Nothing
  here speaks to those languages.
- **Commercial systems are incomplete**: Azure from cached responses only, none for German or LeaP
  English; Lingolix only on speechocean762 and Heroico; Chivox only on 299-item samples of two sets, with
  MP3 input. No other commercial service was run.
- **Systems outside the scope** (single-task research models, general speech models, large audio
  language models that need a GPU) were not run; this page makes no claim about them.
- **LeaP states no licence.** Its results are reported for evaluation; the corpus is not redistributed.
- **Training overlap**: Pronunciada, OpenPronounce and its student were fitted on speechocean762 train
  (not test); OpenPronounce compared design choices on the speechocean762 test split (round 19); none
  used L2-ARCTIC, EpaDB, Heroico, the Speech Accent Archive or LeaP.
- **The Pronunciada rows hold for the merged code** (`main` fce7918 with this benchmark, the size /
  CPU-speed work and the two-layer text front end), not a release: they were scored with fce7918, and a
  seeded sample of 200 items (50 each of en, zh, es, de; seed 20261123) re-scored with the merged code gives
  outputs identical to the cached ones in every field except timing, for fp32 and int8 alike. They differ
  from the 1.0.2 cache used by round 19 and by the vendor pilot reports.
- **Cost figures were taken on a shared machine** (1-minute load 1.8 to 4.2 for the table rows); the
  ranking is clear, the absolute times are somewhat pessimistic.

## Files

- `bench/learners/leap.py` (LeaP build), `bench/learners/suite.py --four`, `bench/learners/evaluate.py`
  (definitions, LeaP tests, LS4).
- `bench/learnerbench/`: `run_pronunciada.py`, `run_zipa.py`, `report.py`, `tables.py`, `systems.json`;
  OpenPronounce runs through `bench/rivals/openpronounce.py` (`OPENPRONOUNCE_WORK`, `OPENPRONOUNCE_VENV_PY`);
  cost through `bench/ondevice.py`.
- A further Pronunciada backbone (for example an on-device model) is scored with
  `python -m bench.learnerbench.run_pronunciada --variant fp32 --backbone FILE --name NAME` and appears in
  every table with `LEARNERBENCH_EXTRA=NAME python -m bench.learnerbench.report`.
