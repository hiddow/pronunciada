# Issue 12: tone on one-syllable Mandarin prompts (2026-11-30)

[moglearn/pronunciada#12](https://github.com/moglearn/pronunciada/issues/12) reports a low
`SyllableResult.tone_prob` on clean isolated syllables and names three causes: (1) the window of
the last syllable is cut short because ZIPA's CTC alignment puts the final vowel on one frame;
(2) the per-utterance log-F0 z-score removes the pitch register when there is only one syllable;
(3) the tone model reads a full 214 tone 3 as tone 4 (cut short) or tone 2 (whole contour).

**Change:** for a one-syllable prompt the tone model runs at five assumed registers (the normalised
log-F0 shifted by -1, -0.5, 0, +0.5, +1) and each tone keeps its largest probability
(`pronunciada/prosody/__init__.py`, `ISOLATED_OFFSETS`). Prompts with two or more syllables are
bit-identical. `PRONUNCIADA_TONE_ISOLATED=0` restores the single pass. Cause 1's fix was tested and
left out; cause 3 is not fixed.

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

## Cause 3 and what is left

Tone 3 is still flagged on 99 % of native isolated syllables. A pitch-only logistic regression
trained on the DEV clips (12 contour points, slopes, range, dip position, duration) reached AUC 0.79
on TEST, against 0.73 for the tone model, but still misread the issue's 你 and 肿, and with
one tone-2 character in the data it cannot be checked on unseen characters. A proper fix is a tone
path trained on isolated syllables (Common Voice has about 17,000 validated and 15,000 unvalidated
single-character clips under CC0, but only 12 characters), tested on characters it never saw.

## Published benchmarks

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

Scripts and data for this note: `~/.cache/pronunciada/issue12/` (tools/, cv/manifest.jsonl,
notes/prereg.md).
