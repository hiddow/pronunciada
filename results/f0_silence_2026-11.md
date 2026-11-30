# The pitch tracker in digital silence (November 2026)

**What changes.** `pronunciada/prosody/f0.py` computed the cross-correlation term of the YIN
difference function with a single-precision FFT. Where a recording is digital silence (samples
exactly 0), the true correlation is exactly constant, and the FFT's rounding noise decided whether
the tracker reported a voiced frame and which pitch. The tone and stress models read those frames,
so a recording made one part in a million louder could move a tone or stress probability by up to
0.30. The change sums the correlation directly in double precision and rounds it to single
precision (`_correlation`), which gives the same values as the C++ core and as the reference of
the C++ parity check (identical on every frame of the clips compared). The FFT route is still in
the file behind `PRONUNCIADA_F0_FFT=1`, only so that before and after can be measured.

Sections 1 to 3 were measured with `scripts/f0_silence_check.py` before any benchmark test recording
was scored with the change; section 4 has every benchmark scored again. Package 1.1.6, `Scorer(lang)` (the default product), FLEURS train clips.

## 1. Time per sentence

60 clips each (the C++ parity clips; 10.2 to 10.6 s of speech on average), both versions on the
same scorer, alternating, after a warm-up. Apple M-series laptop.

| | Mandarin, before | Mandarin, after | English, before | English, after |
|---|---|---|---|---|
| whole sentence, median | 127 ms | 140 ms | 129 ms | 143 ms |
| whole sentence, mean | 129 ms | 142 ms | 133 ms | 149 ms |
| pitch tracker alone, median | 10 ms | 24 ms | 10 ms | 24 ms |

About 13 to 15 ms more per sentence, 10 to 11 %. Two faster forms of the same sum (one batched
`einsum`, a chunked matrix product) gave bit-identical values on 20 clips but saved only about
3 ms, so the plain loop over lags stayed.

## 2. What moves on the 600 parity clips

60 clips per language, every number the C++ parity check compares (sentence probability and the
four sentence scores, nativeness; per word the probability, its parts and the 0-10 score; per
syllable the tone, stress and character scores; per sound the probabilities, the 0-2 score and the
length probability): 325,864 values.

| language | clips with any change | values changed | clips with a change over 1e-4 | values over 1e-4 | largest change | what moves over 1e-4 |
|---|---|---|---|---|---|---|
| English | 59 | 910 | 1 | 1 | 1.1e-4 | stress |
| German | 60 | 894 | 7 | 44 | 0.090 | stress, word probability |
| Spanish | 51 | 887 | 1 | 1 | 1.4e-4 | stress |
| French | 0 | 0 | 0 | 0 | 0 | |
| Italian | 59 | 1,284 | 9 | 127 | 0.050 | stress, word probability |
| Japanese | 0 | 0 | 0 | 0 | 0 | |
| Korean | 0 | 0 | 0 | 0 | 0 | |
| Portuguese | 59 | 951 | 4 | 89 | 0.069 | stress, word probability |
| Russian | 60 | 1,191 | 12 | 146 | 0.083 | stress, word probability |
| Mandarin | 60 | 3,040 | 9 | 151 | 0.30 | tones, character and sentence scores |
| **all** | **408 of 600** | **9,157 (2.8 %)** | **43 of 600** | **559** | **0.30** | |

French, Japanese and Korean do not read the pitch track in the default product, so nothing moves
there. Everywhere else almost every clip changes a little (most changes are far below 1e-4); 43
clips change by more than 1e-4, and those are the clips with digital silence where a stress or tone
decision flipped.

**The 1e-6-louder test.** Each clip scored again one part in a million louder, before and after:

| | clips moving by more than 1e-4 | largest move |
|---|---|---|
| before (FFT) | 38 of 600 | 0.30 (a Mandarin tone) |
| after (direct) | 16 of 600 | 0.021 (a Russian stress probability) |

So the large swings are gone, but the test does not become fully stable. The 16 clips that still
move do so through ordinary branch flips of the score models on a 1e-6 change of the input
(English 0-10 word score, Spanish and Russian stress, a Japanese vowel-length probability that
moves by the same 6.3e-3 before and after, small Mandarin tone moves up to 1.5e-3). 11 of the 16
moved as much or more before the change; 5 clips that were stable before now move a little (at
most 1.5e-3).

## 3. How much benchmark audio contains digital silence

Longest run of samples that are exactly 0, by decoding the audio only (nothing scored). A recording
counts when it has a run of 25 ms or more.

| data set | recordings | with a run of exact zeros of 25 ms or more | longest run |
|---|---|---|---|
| learner benchmark: speechocean762 | 2,500 | 14 (0.6 %) | 0.15 s |
| learner benchmark: SAA | 200 | 12 (6 %) | 1.0 s |
| learner benchmark: OMPAL | 745 | 0 | |
| learner benchmark: HEROICO | 600 | 0 | |
| learner benchmark: LEAP de / en | 742 / 700 | 1 / 0 | 0.05 s |
| learner benchmark: LEAP de / en, later readings | 204 / 201 | 0 / 0 | |
| learner benchmark: L2-ARCTIC | 900 | 53 (6 %) | 0.20 s |
| learner benchmark: EpaDB | 1,263 | 24 (1.9 %) | 1.2 s |
| learner benchmark: SPLLOC (and its unequalised copy) | 4,486 / 3,439 | 0 / 0 | |
| learner benchmark: L2FOC fr / it | 562 / 505 | 513 (91 %) / 500 (99 %) | 7.5 s / 11.4 s |
| learner benchmark: L3HK fr / de / es | 1,509 / 2,440 / 1,874 | not scanned: the audio is not on this machine | |
| scoreboard: speechocean762 test | 2,500 | 14 (0.6 %) | 0.15 s |
| scoreboard: L2-ARCTIC test | 900 | 53 (6 %) | 0.20 s |
| scoreboard: EpaDB test | 1,263 | 24 (1.9 %) | 1.2 s |
| scoreboard: OMPAL test / dev | 745 / 1,105 | 0 / 0 | |
| scoreboard: FLEURS test en | 400 | 138 (35 %) | 0.34 s |
| scoreboard: FLEURS test de | 400 | 238 (60 %) | 0.04 s |
| scoreboard: FLEURS test es | 400 | 357 (89 %) | 0.38 s |
| scoreboard: FLEURS test fr | 400 | 165 (41 %) | 0.15 s |
| scoreboard: FLEURS test it | 400 | 363 (91 %) | 0.37 s |
| scoreboard: FLEURS test ja | 400 | 47 (12 %) | 0.04 s |
| scoreboard: FLEURS test ko | 382 | 178 (47 %) | 0.09 s |
| scoreboard: FLEURS test pt | 400 | 153 (38 %) | 0.27 s |
| scoreboard: FLEURS test ru | 400 | 258 (65 %) | 0.42 s |
| scoreboard: FLEURS test zh | 400 | 131 (33 %) | 0.56 s |
| scoreboard: FLEURS swap sets (1,500 distinct files) | 1,500 | 772 (51 %) | 0.54 s |
| scoreboard: cv-real test | 4,396 | 2,639 (60 %) | 5.1 s |

The learner benchmark's speechocean762, L2-ARCTIC and EpaDB sets are the same recordings as the
scoreboard's. OMPAL, the main Mandarin tone set, has no digital silence.

## What this means for a decision

- Learner sets: little digital silence except L2FOC (nearly every recording) and, to a lesser
  degree, L2-ARCTIC and SAA. L2FOC is French and Italian: French does not read the pitch track;
  Italian does (stress), so the Italian L2FOC numbers can move.
- FLEURS test and cv-real: a third to nine tenths of the recordings have digital silence. On the
  parity clips the change moved values over 1e-4 on about 10 % of the clips in the languages that
  read the pitch track (43 of 420); the scoreboard's stress and tone numbers on those sets would move by a similar
  share. How far each table moves is unknown until it is re-scored, which this note does not do.
- Speed: about 10 % slower per sentence.
- The C++ core already computes the direct sum, so after the change the Python package and the C++
  core agree on the clips the C++ parity check now has to explain with its direct-correlation
  reference.

Tests: the full suite on this branch, with the service key variables unset, 1,273 passed and 2
skipped (136 s).

## 4. Every benchmark scored again (29 November 2026, evening)

Sections 1 to 3 were written before any benchmark recording was scored with the change. The rules
for this step were written down first
([prereg_2026-11-28.md](prereg_2026-11-28.md), amendment 12): every Pronunciada row of every table
is computed again, the change is adopted whatever the direction, and the values before and after
are stated. Scored at commit `775e90c` (package 1.1.6 plus this change), the 52 MB model and the
full model, every recording from scratch: 22,870 learner-benchmark recordings per model (the 5,823
L3HK ones on three rented machines, the rest on the laptop), the comparison with Azure on its
cached responses, the ZIPA-alone comparison. The scoreboard tables were computed twice, once by the
scripts in the checkout and once by the isolated suite (`bench.opt.suite`); the two agree on every
value.

### Headline figures

| | before | after |
|---|---|---|
| learner benchmark: significantly better / no significant difference / significantly worse, of 163 | 118 / 45 / 0 | 118 / 45 / 0 |
| the same per system (OpenPronounce, Azure, OpenPronounce distilled, Chivox, TonePerfect, Lingolix) | | identical |
| overall score | 0.831 | 0.831 |
| comparison with Azure, the scoreboard's five classes, of 84 | 55 / 18 / 0 / 11 / 0 | 55 / 18 / 0 / 11 / 0 |
| rows of that comparison that changed class | | none |
| against ZIPA alone: significantly ahead, of 60 | 50 | 50 |

### How much moved underneath

Stored outputs of the 52 MB model (any stored score of a recording differing by more than 0.0001):

| test set | recordings | changed | largest change |
|---|---|---|---|
| L2FOC Italian | 505 | 43 | 0.047 (a word probability) |
| OMPAL | 745 | 8 | 0.063 (a syllable's tone probability) |
| L2-ARCTIC, Speech Accent Archive, speechocean762, L3HK German, L3HK Spanish | 7,914 | 1 each | 0.001 |
| EpaDB, Heroico, L2FOC French, LeaP (both languages, both readings), L3HK French, SPLLOC2 (both forms) | 13,706 | 0 | |

Tables (numbers that differ at all / by 0.001 or more, timings aside):

| table | numbers | differ | by 0.001 or more |
|---|---|---|---|
| learner benchmark results | every row, every system | 28 | 4, all p-values of the 52 MB model against the full model on OMPAL |
| English against Azure | 2,541 | 117 | 0 |
| swap benchmark against Azure, ten languages | 3,380 | 228 | 5 (p-values and one interval bound; Russian near-swap AUC 0.915 to 0.914) |
| OMPAL against Azure | 1,261 | 376 | 3 (tone-only AUC 0.855 to 0.856) |
| Common Voice | 833 | 39 | 0 |
| ZIPA alone | 1,172 | 147 | 0 |
| contrast audit | 4,480 | 19 | 0 |
| coaching tables (three), Japanese length | 481 | 0 | 0 |

The share of benchmark audio with digital silence (section 3) is large, but the frames it changes
rarely decide a score: the tone and stress models read the pitch of voiced speech, and the changed
frames are the silent ones around it.

One thing the re-scoring cleared up on the side: the full model's stored outputs for several sets
dated from an earlier commit than the 52 MB model's. Both models' rows now come from one commit.
No table value of the full model changed by 0.001 or more because of it.

### Speed

`bench.ondevice`, 200 speechocean762 recordings (3.4 s on average), the 52 MB model, the earlier
method (`PRONUNCIADA_F0_FFT=1`) and the new one run back to back, twice, on a laptop that had just
finished the re-scoring (load average 2.4 to 4.5):

| threads | before (two runs) | after (two runs) | recorded figure |
|---|---|---|---|
| 4 | 57.0 ms, 56.0 ms | 60.8 ms, 62.1 ms | 60.8 ms |
| 1 | 117.9 ms, 121.5 ms | 122.2 ms, 124.8 ms | 126.1 ms |

About 4 to 5 ms more per sentence. Peak memory is unchanged (about 0.33 GB). The full model:
56.4 ms (4 threads) and 105.4 ms (1 thread).
