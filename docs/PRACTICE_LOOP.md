# Building a practice loop on Pronunciada

Pronunciada grades pronunciation and does not teach it. It reports how likely a rater is to
accept each sound, word and sentence and where each one is in the recording. This page shows
people who build language-learning apps how to add the teaching part.

The loop has five steps:

1. Find the weakest sound.
2. Cut that word out of the learner's recording.
3. Cut the same word out of a model recording and play the two back to back.
4. Show how the target sound is made.
5. Let the learner try again and score the same sound.

Every step uses only what Pronunciada measures well, which is the score, the timing and the
sound the text calls for. No step needs the system to name the wrong sound the learner made.
The last section explains why.

The code below is the whole loop for one sentence. The example is a learner reading "It was a
beautiful day for a float" (`site/samples/en-learner-1.mp3` in this repository). The experts who
rated that recording marked one error, a dropped /l/ in "float".

## 1. Find the weakest sound

```python
import pronunciada

text = "It was a beautiful day for a float"
scorer = pronunciada.Scorer("en")
attempt = scorer.score("attempt.wav", text)

if attempt.audio["retry_recommended"]:       # clipped, noisy or mostly silence
    ...                                      # ask for a new recording before judging anything

said = [(i, w) for i, w in enumerate(attempt.words) if not w.omitted]
wi, word = min(said, key=lambda iw: iw[1].prob)
pi, sound = min(enumerate(word.phones), key=lambda ip: ip[1].prob)

word.text, word.prob        # "float", 0.09
sound.ipa, sound.prob       # "l", 0.26
```

Pick one sound per attempt, because a learner can work on one thing at a time.

If the weakest word scores above 0.5, a rater would probably accept all of it. Say so and move
to the next sentence. Words with `omitted` set were not said at all. Advise the learner to say
the word, because there is nothing to cut.

Some languages have a second thing to check besides the sounds:

| Language | Also look at | Field |
| --- | --- | --- |
| Mandarin | the tone of each syllable | `word.syllables[k].tone_prob`, with `tone_expected` |
| Japanese | long and short sounds | `phone.length_prob`, with `length_expected` |
| English, Spanish, German, Italian, Portuguese, Russian | which syllable is stressed | `word.syllables[k].stress_prob` |

Treat the lowest of these the same way as the lowest sound. The rest of the loop does not change.

## 2. Cut the word out of the learner's recording

```python
import soundfile as sf
from pronunciada.audio import load_audio

def cut(path, start, end, pad=0.15):
    wav = load_audio(path)                   # mono, 16 kHz
    return wav[max(0, int((start - pad) * 16000)):int((end + pad) * 16000)]

sf.write("you.wav", cut("attempt.wav", word.start, word.end), 16000)
```

Cut out the whole word and not the single sound. A sound's `start` and `end` mark where it was
found, and that span is usually only 20 to 40 ms long. Nobody can recognise a sound that short
out of context. The padding keeps the first and last sounds of the word from being clipped.

## 3. Cut the same word out of a model recording

You supply the model recording. It can be a native speaker reading the sentence or the voice
your app already uses to read it aloud. Score it against the same text and the word has the
same index.

```python
model = scorer.score("model.wav", text)
target = model.words[wi]

sf.write("model_word.wav", cut("model.wav", target.start, target.end), 16000)
```

Check `target.prob` before using the clip. A model recording that scores low on the word you
are about to hold up as the example has something wrong with it, such as a different sentence,
a mispronounced name or a bad synthetic voice. Do not play it to a learner.

Now play `model_word.wav`, then `you.wav`, then `model_word.wav` again. This step does the
teaching, because the learner hears the difference on the exact word right after saying it.

## 4. Show how the target sound is made

The target sound is known for certain because it comes from the text. A person can therefore
write the advice once per sound and the app can look it up:

```python
HOW_TO = {
    ("en", "l"): "Touch the tip of your tongue to the ridge behind your top teeth and keep "
                 "your voice on. Hold it for a moment before the vowel.",
    # one entry per sound of each language you teach
}
advice = HOW_TO[("en", sound.ipa)]
```

English has 40 sounds as Pronunciada counts them and the other languages have between 27 and
69, so the table is short enough to write by hand. It is the part of your app a teacher should
review. `pronunciada.articulatory.describe(sound.ipa)` gives the phonetic name of any sound
("voiced alveolar lateral approximant" for /l/) as a starting point, and
[docs/PHONES.md](PHONES.md) lists every sound of every language.

Advice written for speakers of one first language works better still, because a Spanish speaker
and a Japanese speaker miss the English /l/ for different reasons. If you know the learner's
first language, key the table on it too.

## 5. Try again and score the same sound

```python
again = scorer.score("attempt2.wav", text)
again.words[wi].phones[pi].prob
```

The text is the same, so `wi` and `pi` point at the same word and sound. Compare the new score
with a fixed bar and not with the previous attempt. A bar of 0.5 means a rater would probably
accept the sound. How much a score moves between two readings by the same person has not been
measured yet, so a rise from 0.26 to 0.34 should not be shown as progress. A move across the
bar can be.

## Minimal-pair drills

Some lessons are about two sounds a learner confuses, such as "ship" and "sheep" or "light" and
"right". For those there is a sharper question than "was it acceptable?":

```python
res = scorer.score("clip.wav", "Look at the ship")
res.contrast(3, 1, against="i")      # word 3 = "ship", sound 1 = /ɪ/
# {"expected": "ɪ", "against": "i", "prob": 0.04, ...}
```

`prob` is the probability that the speaker said the expected sound and not the one named. The
drill supplies both sounds, so the system does not have to guess the second one.

It was checked on native recordings scored against a text that asks for the other sound of the
pair. The hardest English case is a tense vowel said for a lax one, as in "sheep" where the
text says "ship". It caught 96 % of those at 5 % false alarms, where the main score caught 50
%. Across ten languages it caught 96 % on average, against 83 % for the main score
([results/sound_feedback_2026-12.md](../results/sound_feedback_2026-12.md)).

It has two limits. First, it is built for drills and does not replace a phonetician. Of the
substitutions that phoneticians marked in real learner speech, it flags 79 % in one English
test set and 20 to 25 % in two others that are annotated more finely. Second, it says nothing
useful about a sound that was dropped. The main score covers that case.

## Why the loop never says "you said X"

Telling a learner which wrong sound they made is the obvious feature, and Pronunciada can
attempt it (`result.coaching()` and `result.sound_feedback()`, described in
[docs/COACHING.md](COACHING.md)). Measured against phoneticians' transcriptions of real
learners, the best guess is right about half the time (52 % of 6,498 substitutions), and only
one substitution in twenty-five gets a guess sure enough to show as fact. That is too little to
build a lesson on, because a wrong diagnosis makes the learner change something that was fine.

The loop reaches the same goal another way. The score locates the problem, the two clips let
the learner hear it and the lookup explains how to fix it. Each part is either measured or
written by a person.

## What is and is not measured

| Step | Rests on | Status |
| --- | --- | --- |
| Which sound is weakest | the sound and word scores | benchmarked against expert ratings of learners in six languages ([results/learner_benchmark.md](../results/learner_benchmark.md)) and on changed words in all ten |
| Where to cut | word timing | used as is; cut whole words with padding |
| The model clip | your recording, checked by its own score | yours |
| How to make the sound | the target sound from the text, your table | yours |
| Did it improve | a fixed bar on the new score | change between two attempts is not measured |
