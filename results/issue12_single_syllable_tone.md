# Issue 12: tone on one-syllable Mandarin prompts (2026-11-30)

[moglearn/pronunciada#12](https://github.com/moglearn/pronunciada/issues/12) reports a low
`SyllableResult.tone_prob` on clean isolated syllables and names three causes: (1) the window of
the last syllable is cut short because ZIPA's CTC alignment puts the final vowel on one frame;
(2) the per-utterance log-F0 z-score removes the pitch register when there is only one syllable;
(3) the tone model reads a full 214 tone 3 as tone 4 (cut short) or tone 2 (whole contour).

**Changes**, both for one-syllable prompts only (prompts with two or more syllables are
bit-identical):

1. *Register offsets* (part 1 below): the sequence tone model runs at five assumed registers (the
   normalised log-F0 shifted by -1, -0.5, 0, +0.5, +1) and each tone keeps its largest probability
   (`ISOLATED_OFFSETS` in `pronunciada/prosody/__init__.py`).
2. *Isolated-syllable head* (part 2 below, added the same day): a small gradient-boosted tree model
   (`pronunciada/prosody/isolated.py`, `data/prosody/tone_zh_isolated.npz`, 0.9 MB, numpy only)
   reads those five sets of probabilities and the pitch contour of the syllable and gives the
   probabilities of tones 1-4. Neutral tone falls back to 1.

`PRONUNCIADA_TONE_ISOLATED=register` keeps only change 1; `=0` turns both off. Cause 1's fix (a
longer window) was tested and left out. Cause 3 (the full 214 tone 3) is what change 2 addresses.

# Part 1: register offsets

## Data

- **Common Voice 22.0 zh-CN** (CC0), `other.tsv` shards 14 and 15 of the Hugging Face mirror used by
  `bench/cv_build.py`: 3,000 clips of one character each, 一 三 七 八 (tone 1), 零 (2), 五 九 否 (3),
  二 四 六 是 (4); at most 250 per character and one per speaker and character; 1,066 speakers,
  split by a hash of the speaker into DEV (choice) and TEST (539 speakers, 1,523 scored clips;
  looked at once). These clips are unvalidated, so some hold noise or another word. Without the
  178 TEST clips whose sounds the scorer rejects (sounds probability below 0.5), the picture is the
  same: FA 0.654 / 0.683 / 0.546 and AUC 0.751 / 0.739 / 0.749 (current / cause 1 / shipped).
- **The six clips attached to the issue**, evaluation only.
- Open TTS (Kokoro v1.1-zh, VITS AISHELL-3, MeloTTS) was tried first and dropped: on single
  characters their pitch contours often do not match the tone asked for (a dipping 中, a falling 好).

The rule (lowest DEV share of natives flagged among variants whose DEV AUC is at most 0.01 below the
current code; ship only if TEST confirms and no tone of the issue's clips gets worse) was written
before any Common Voice score was looked at.

## Results, Common Voice TEST speakers

FA = share of native clips with tone_prob < 0.5 for the tone they said. AUC = tone_prob of the
said tone against tone_prob as if each other tone had been expected (would a wrong tone be
caught). Paired speaker bootstrap, 1,000 resamples.

| | current | cause 1: whole voiced stretch | **shipped: five registers** |
|---|---|---|---|
| FA, all | 0.668 | 0.699 | **0.567** (Δ −0.101 [−0.116, −0.087]) |
| FA, tone 1 (517) | 0.809 | 0.859 | 0.652 |
| FA, tone 2 (132) | 0.356 | 0.371 | 0.258 |
| FA, tone 3 (349) | 0.997 | 0.997 | 0.991 |
| FA, tone 4 (525) | 0.389 | 0.425 | 0.278 |
| AUC | 0.733 | 0.717 | 0.730 (Δ −0.003 [−0.007, +0.001], n.s.) |
| mean tone_prob | 0.392 | 0.375 | 0.458 |

On DEV the two changes together (window + registers) had AUC 0.698, 0.015 below the current code,
so they failed the rule.

For scale: on native FLEURS sentences the same AUC is 0.976. Even after this change, a single
syllable's tone_prob separates right from wrong tones far less well than in a sentence.

## Results, the issue's clips (tone_prob)

Cause 1 here bridges unvoiced gaps of up to 30 ms and extends the nucleus too, so its 菊 values
differ a little from the issue's (0.851 and 0.819).

| clip | current | cause 1 | shipped |
|---|---|---|---|
| studio 中 zhong1 | 0.335 | 0.297 | 0.483 |
| studio 菊 ju2 | 0.670 | 0.830 | 0.670 |
| native male 菊 ju2 | 0.343 | 0.752 | 0.353 |
| studio 你 ni3 | 0.109 | 0.085 | 0.213 |
| studio 肿 zhong3 | 0.106 | 0.074 | 0.142 |
| studio 重 zhong4 | 0.844 | 0.810 | 0.867 |

Cause 1 is real on the two 菊 clips, but on the 1,523 Common Voice clips it helps tone 2 a little,
hurts tone 1 and lowers AUC. The tone model was trained on windows cut this way, including at the
end of sentences: on 300 FLEURS train sentences, extending every sentence-final syllable lowered
their mean tone_prob (0.681 to 0.669) and their AUC (0.947 to 0.939).

## What part 1 leaves

Tone 3 is still flagged on 99 % of native isolated syllables. A pitch-only logistic regression
trained on the DEV clips (12 contour points, slopes, range, dip position, duration) reached AUC 0.79
on TEST, against 0.73 for the tone model, but still misread the issue's 你 and 肿, and with
one tone-2 character in the data it cannot be checked on unseen characters. A proper fix is a tone
path trained on isolated syllables, tested on characters it never saw: part 2.

## Published benchmarks (part 1)

Every Mandarin benchmark the README and the site cite was run twice on 30 November, on `main`
(8a0544b) and on this branch, with separate caches: `bench.eval_ompal` (ours, report),
`bench.eval_languages --lang zh` (FLEURS native acceptance, planted errors, word swaps and tone
swaps), `bench.eval_cv --locales zh-CN,zh-TW`. The `main` run reproduces every published number
exactly (only the latency timings differ).

| table | numbers compared | changed by this branch |
|---|---|---|
| `ompal.json` (OMPAL characters and sentences, test and dev) | 1,252 | none |
| `languages.json`, zh (FLEURS native acceptance, planted errors) | 118 | none (latency timings only) |
| `swap_ours_vs_azure.json`, zh (word swaps, tone swaps) | 454 | none |
| `cv_real.json`, zh-CN and zh-TW | 118 | 9, all secondary scores of zh-CN Test A |

The nine are three secondary AUCs and their intervals in `results/cv_real.md` (zh-CN, Test A,
rejected vs accepted clips): `ours:accuracy` 0.714 → 0.707, `ours:word_mean` 0.748 → 0.747,
`ours:word_min` 0.735 → 0.734. The primary score (0.766) and zh-TW do not move. 42 of the 193
rejected zh-CN test clips are one-character prompts (Common Voice's single-word recordings) against
1 of the 193 accepted ones, so raising the tone probability of one-character prompts raises the
rejected side. Neither the README nor the site quotes these three numbers. The maintainer accepted
the dip on 30 November 2026; `results/cv_real.md` and `results/tables/cv_real.json` on this branch
carry the three new cells (only the zh-CN Test A results were replaced, from the branch run; the
file's code fingerprint still names the last full run).

# Part 2: the isolated-syllable head

## Data

- **Common Voice 22.0 zh-CN** one-character clips, now 9,888: the 3,000 of part 1 plus 6,888 from
  `other.tsv` shards 9-13 (at most 800 per character, one per speaker and character), same
  speaker-hash split. DEV speakers train, TEST speakers test.
- **AISHELL-3** (Apache-2.0, the 6,837 sentences on this laptop): the last syllable of each sentence
  cut out of it (from the final syllable's first aligned phone, 30 ms earlier, to the end of the
  file, 0.3 s of silence in front), labelled with AISHELL-3's surface tone. Neutral-tone finals and
  clips whose character the scorer would read with another tone on its own are dropped. 1,147
  characters. Train speakers train; the 20 test speakers (625 clips) test. AISHELL-3 train also
  trained the sequence tone model, AISHELL-3 test did not.
- The six clips of the issue, test only.

Rule written before any of these clips was scored: `results/prereg_issue12.md` (part 2).
Settings chosen by speaker-grouped 5-fold cross-validation inside the training clips: gradient
boosting (400 rounds, 31 leaves) over logistic regression (AUC 0.938 against 0.857 on Common Voice,
0.902 against 0.874 on AISHELL-3); a logit shift of +0.659 makes the head accept wrong tones as
often as the sequence model does on the training clips (WA = share of wrong-tone checks with
tone_prob >= 0.5).

## Results (looked at once, settings frozen)

Speaker bootstrap, 500 resamples, 95 % intervals of head minus current.

| | current (part 1) | head | Δ [95 % CI] |
|---|---|---|---|
| **Common Voice TEST**, 4,902 clips, 868 speakers | | | |
| natives flagged (FA) | 0.556 | **0.195** | [−0.377, −0.346] |
| tone 1 / 2 / 3 / 4 flagged | 0.609 / 0.258 / 0.984 / 0.266 | 0.157 / 0.211 / **0.291** / 0.156 | tone 3: [−0.721, −0.667] |
| wrong tones accepted (WA) | 0.121 | 0.090 | [−0.038, −0.023] |
| AUC right vs wrong tone | 0.735 | **0.937** | [+0.194, +0.210] |
| **AISHELL-3 TEST**, 625 cut syllables, 20 speakers | | | |
| natives flagged | 0.499 | 0.290 | [−0.237, −0.178] |
| tone 1 / 2 / 3 / 4 flagged | 0.636 / 0.468 / 1.000 / 0.185 | 0.189 / 0.432 / 0.480 / 0.190 | tone 3: [−0.621, −0.414] |
| wrong tones accepted | 0.098 | **0.136** | [+0.018, +0.062] |
| AUC | 0.816 | 0.884 | [+0.052, +0.084] |
| **Tone 3 character never seen in training** (head refit without it; Common Voice TEST) | | | |
| 五 / 九 / 否 flagged | 0.995 / 0.972 / 0.985 | 0.655 / 0.382 / 0.408 | |

The issue's clips (tone_prob; tone heard in brackets where it is wrong):

| clip | current (part 1) | head |
|---|---|---|
| studio 中 zhong1 | 0.483 | 0.985 |
| studio 菊 ju2 | 0.670 | 0.885 |
| native male 菊 ju2 | 0.353 | 0.749 |
| studio 你 ni3 | 0.213 (heard 4) | 0.993 |
| studio 肿 zhong3 | 0.142 (heard 4) | 0.998 |
| studio 重 zhong4 | 0.866 | 0.980 |

Every condition of the rule holds. Not in the rule, and worse: on the AISHELL-3 test syllables the
head accepts a wrong tone more often than the current code (13.6 % against 9.8 % of wrong-tone
checks). On Common Voice it accepts fewer (9.0 % against 12.1 %). Tone 3 on a character the head
has never seen is flagged 38-66 % of the time: much better than 97-100 %, far from solved. 五 is
the hardest (a vowel-only syllable, often creaky).

The runtime (`pronunciada/prosody/isolated.py`) reproduces the trained model on all 15,588 captured
clips: identical features, probabilities within 1e-8. It adds about 0.4 ms to a one-syllable
prompt.

## Published benchmarks (part 2)

All Mandarin benchmarks were run again on the code with the head (same scripts, a fresh cache)
and compared with the tables on `main` after part 1:

| table | numbers compared | changed by the head |
|---|---|---|
| `ompal.json` | 1,252 | none |
| `languages.json`, zh | 118 | none (latency timings only) |
| `swap_ours_vs_azure.json`, zh | 454 | none |
| `cv_real.json`, zh-CN and zh-TW | 118 | 9, the same secondary scores of zh-CN Test A |

| zh-CN Test A, secondary AUC | 1.1.7 | part 1 | part 2 |
|---|---|---|---|
| `ours:accuracy` | 0.714 | 0.707 | 0.695 |
| `ours:word_mean` | 0.748 | 0.747 | 0.748 |
| `ours:word_min` | 0.735 | 0.734 | 0.736 |

Same cause as in part 1: 42 of the 193 rejected zh-CN clips are one-character prompts. The
maintainer accepted this dip too on 30 November 2026; `results/cv_real.md` and
`results/tables/cv_real.json` carry the part-2 values (zh-CN Test A results only).

Scripts: `bench/prosody/issue12/` (run in `~/.cache/pronunciada/issue12/`).
