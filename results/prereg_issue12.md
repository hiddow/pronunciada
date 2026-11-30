# Issue 12: single-syllable tone, decision rule (written 2026-11-30 before any Common Voice score was looked at)

Data: 3,000 Common Voice 22.0 zh-CN clips (CC0, other.tsv shards 14-15, unvalidated), one character
each: 一三七八 (tone 1), 零 (2), 五九否 (3), 二四六是 (4). At most one clip per speaker per character.
Split by speaker hash: DEV (choose) / TEST (confirm, looked at once). Plus the 6 clips attached to the
issue (evaluation only). TTS clips (Kokoro, VITS AISHELL-3, Melo) were dropped as ground truth: their
single-character contours often do not match the intended tone.

Scope of any change: utterances whose reference has exactly one syllable. Every other input must give
bit-identical output (so the published sentence benchmarks cannot move).

Metrics (per clip, the intended tone t):
  FA   = share of clips with tone_prob(t) < 0.5 (native speaker flagged), lower is better
  AUC  = tone_prob of the intended tone vs tone_prob computed as if each other tone were expected,
         on the same clips (would a wrong tone be caught), higher is better
  mean = mean tone_prob(t)
Clips whose sounds the scorer rejects (word sounds_prob < 0.5) are reported separately and kept in a
secondary row (unvalidated clips may hold the wrong word or noise).

Rule: pick the variant with the lowest DEV FA among those whose DEV AUC is not more than 0.01 below
the current code. Ship it if on TEST: FA is lower than the current code's, AUC is not more than 0.01
below, and on the issue's clips no tone gets a lower mean tone_prob. Otherwise ship nothing for that
cause and report.

# Issue 12, part 2: an isolated-syllable tone head (written 2026-11-30, before any new clip was scored)

Candidate: for one-syllable prompts only, a small multinomial classifier over tones 1-4 whose inputs
are (a) the shipped tone model's probabilities at the five register offsets (25 numbers, log) and
(b) contour features of the F0 track over the voiced stretch around the aligned syllable (shape in
semitones relative to its own mean, slopes, dip position and depth, rise after the dip, duration,
voiced share). No ZIPA activations or spectra of its own (so it cannot learn which character it is
beyond what the shipped model already sees). tone_prob = the head's probability of the expected tone
(+ alternatives). Neutral tone and tone sets the head cannot express fall back to the shipped path.

TRAIN: AISHELL-3 train-speaker sentences, last syllable cut out (AISHELL-3 surface tone label;
clips whose isolated pronunciation per the scorer differs from the label are dropped) + Common Voice
single characters from DEV speakers (both samples). Settings chosen by speaker-grouped
cross-validation inside TRAIN only.

TEST (looked at once, after the settings are frozen):
  T1  Common Voice TEST speakers (both samples)
  T2  AISHELL-3 TEST-speaker sentences, last syllable cut out
  T3  the six clips attached to the issue
  T4  Common Voice TEST, leave-one-character-out: for each of 五 九 否 (tone 3), the head refit
      without that character and scored on it
Compared with: the current main (register path).

Ship if ALL hold:
  T1: AUC (said tone vs other tones) at least +0.03 over current, FA lower, tone-3 FA lower by
      at least 20 points
  T2: AUC not below current - 0.01, FA not higher
  T3: no tone's mean tone_prob lower than current
  T4: for each of 五 九 否, FA lower than current
Otherwise do not ship; report what failed.
frozen: --model gb --iters 400 --leaves 31 --lr 0.05 --b 0.659
