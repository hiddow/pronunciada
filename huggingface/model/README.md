---
license: other
license_name: apache-2.0-and-cc-by-sa-4.0
license_link: https://github.com/moglearn/pronunciada/blob/main/docs/LICENSING.md
library_name: pronunciada
base_model: anyspeech/zipa-small-crctc-500k
base_model_relation: adapter
language:
  - en
  - zh
  - ja
  - es
  - fr
  - de
  - it
  - pt
  - ru
  - ko
tags:
  - pronunciation-assessment
  - mispronunciation-detection
  - speech
  - language-learning
  - onnx
  - on-device
---

<p align="center">
  <img src="https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/banner-sota.jpg" alt="Pronunciada: state-of-the-art pronunciation assessment that runs on your device." width="100%">
</p>

# Pronunciada

State-of-the-art pronunciation assessment that runs on your device. Open source · 10 languages · 52 MB

[Website](https://pronunciada.dev) · [GitHub](https://github.com/moglearn/pronunciada) · [PyPI](https://pypi.org/project/pronunciada/) · [Benchmarks](https://pronunciada.dev/benchmarks/)

Pronunciada scores a language learner's pronunciation sound by sound, in 10 languages, on the learner's own device. It is open source, and on recordings of real learners it is [more accurate than every pronunciation-assessment system it was tested against](https://pronunciada.dev/benchmarks/): Azure, OpenPronounce, Lingolix, TonePerfect and Chivox. Across 163 comparisons with them it is significantly better in 118 and significantly worse in none.

It needs no GPU and no network. A sentence is scored in about 60 ms on a laptop CPU with a 52 MB model, and the audio never leaves the machine.

![Key figures: 118 significant wins and no significant loss against five other systems, 10 languages, a 52 MB model, 57 ms per sentence on a laptop CPU.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/key-figures-q4.jpg)

## What is in this repository

Pronunciada uses [ZIPA](https://huggingface.co/anyspeech/zipa-small-crctc-500k) as its phone recognizer, by default in a 52 MB copy with compressed weights. This repository holds that copy and the small models that Pronunciada adds on top of ZIPA, about 26 MB in total:

| Folder | Contents |
| --- | --- |
| `adapters/` | One output adapter per language. It corrects ZIPA's systematic confusions for that language. |
| `calib/` | Gradient-boosted calibrators that turn the acoustic evidence into acceptance probabilities for phonemes, words and sentences. |
| `prosody/` | Mandarin tone and word stress models (ONNX). |
| `length/` | Japanese vowel length. |
| `coach/` | Small classifiers on ZIPA's intermediate layers for consonant contrasts, such as Korean tense consonants. They feed the coaching tips. |
| `native/` | Accepted native variants per language. |
| `zipa-small-crctc-500k/` | `model.q4.onnx`, a 52 MB copy of ZIPA with its weights stored in 4 or 8 bits. It is the model Pronunciada loads by default. The folder's README says what was changed. |

The small models ship inside the pip package, so there is nothing to download by hand; the pip package always has the current ones. The 52 MB copy is downloaded from here at first use. The full ZIPA model (`precision="fp32"`) is downloaded from the anyspeech repository.

## Use

```bash
pip install pronunciada
pronunciada check clip.wav "It was a beautiful day for a float" --lang en
```

```python
from pronunciada import Scorer

scorer = Scorer("en")
result = scorer.score("clip.wav", "It was a beautiful day for a float")
for word in result.words:
    print(word.text, round(word.prob, 2))
```

## Results

Pronunciada, Microsoft Azure Pronunciation Assessment, OpenPronounce, Lingolix, TonePerfect and Chivox scored the same recordings of language learners, and each system's scores were compared with the judgement of experts and teachers. Pronunciada's overall score is significantly higher than every other system's.

![Overall score on real learner speech, Pronunciada and each other system on the tests both ran. OpenPronounce 0.845 and 0.674, OpenPronounce distilled 0.854 and 0.828, Azure 0.788 and 0.681, Lingolix 0.801 and 0.682, TonePerfect 0.788 and 0.693, Chivox 0.793 and 0.679. Every difference is significant.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/chart-overall-q4.png)

Behind these scores are 163 single comparisons: one system, one measure, one test. Pronunciada is significantly better in 118 of them, and no system is significantly better than Pronunciada in any.

![Head-to-head with every system tested. Significantly ahead, no significant difference, significantly behind: OpenPronounce 37, 21, 0. Azure 22, 7, 0. OpenPronounce distilled 19, 8, 0. TonePerfect 14, 5, 0. Chivox 16, 2, 0. Lingolix 10, 2, 0.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/chart-headtohead-q4.png)

Recordings of learners graded by experts are public for only a few languages. To cover all 10, Pronunciada was also compared with Azure, the cloud service most language-learning apps use, on 84 public tests with the same recordings and text given to both. Pronunciada is significantly better on 55 of them and Azure on none.

![Head-to-head comparisons with Azure by language. Significantly ahead, no significant difference, significantly behind: English 14, 5, 0. Mandarin 7, 9, 0. Japanese 4, 2, 0. Spanish 4, 2, 0. French 5, 1, 0. German 6, 1, 0. Italian 4, 2, 0. Portuguese 4, 2, 0. Russian 4, 2, 0. Korean 3, 3, 0.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/chart-azure-q4.png)

One of those tests runs the same way in all 10 languages. A native recording is scored against a text in which one word was replaced by a word one sound away, and the system has to notice the mismatch. It is not a test on learner speech.

![Changed-word detection in 10 languages, Pronunciada and Azure. English 0.984 and 0.963, Mandarin 0.980 and 0.966, Japanese 0.976 and 0.919, Spanish 0.995 and 0.942, French 0.989 and 0.937, German 0.980 and 0.887, Italian 0.983 and 0.970, Portuguese 0.970 and 0.938, Russian 0.915 and 0.909, Korean 0.973 and 0.937.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/chart-detection-q4.png)

Every result here comes from the 52 MB model that Pronunciada loads by default. It is a compressed copy of the 260 MB ZIPA model and scores the same: 0.831 overall where the full model scores 0.830 ([how it was made and tested](https://github.com/moglearn/pronunciada/blob/main/results/small_model_2026-11-29.md)). On an Apple M3 Pro it scores a 3.4-second sentence in 57 ms with four CPU threads and 121 ms with one, and uses about 0.3 GB of memory. A request to Azure for a nine-second sentence took about two seconds.

![Time to score a 9-second recording: Pronunciada 0.35 s on the laptop with one CPU thread, Azure 2.34 s for the request to the cloud and back.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/chart-speed-q4.png)

The [benchmark page](https://pronunciada.dev/benchmarks/) has every test on real learner speech with its confidence interval, and says what the tests do not show. The [scoreboard](https://github.com/moglearn/pronunciada/blob/main/results/SCOREBOARD.md) has the 84 tests against Azure, which was called through its REST API (region `westus`) in November 2026 and was not tuned on any of this data.

## How it works

![How one word is scored. A learner says "float" without its l. Expected sounds: f, l, oʊ, t. Recognized instead: nothing for the l, and ɔ for the vowel. Probability a rater accepts each sound: 0.83, 0.27, 0.35, 0.56. The word as a whole gets 0.10.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/word.png)

Pronunciada compares the sounds a sentence should contain with the sounds a speech model hears in the recording. The figure follows one word of a learner's recording.

Pronunciada does not retrain a speech model. [ZIPA](https://github.com/lingjzhu/zipa), an open phone recognizer, is used exactly as released for all 10 languages. It listens to the recording and reports the sounds it hears, without seeing the text.

Everything Pronunciada adds sits around ZIPA and comes to 36 MB. A dictionary and the sound rules of each language turn the text into the sounds a speaker should produce. A small adapter corrects ZIPA's habits in each language. For every expected sound, the scorer weighs three explanations: it was said, it was replaced by another sound, or it was dropped. Calibration models fitted on expert-scored speech turn that evidence into the probabilities you get back, and separate small models read tone, stress and length from ZIPA's inner layers.

The design is described in [docs/DESIGN.md](https://github.com/moglearn/pronunciada/blob/main/docs/DESIGN.md).

## Limitations

- The text being read is required. For free speech, transcribe first and pass the transcript.
- Agreement with expert scores has been measured for English and Mandarin only. For the other 8 languages the evidence is native speech with altered text, and Common Voice recordings judged by volunteers.
- A native English speaker's words are marked down a little more often than by Azure: 2.7% score below 0.6, against 2.2%. The difference is not statistically significant.
- The benchmarks compare complete pronunciation-assessment systems: libraries, apps and cloud services. Research models built for a single task were not run.
- Coaching tips still appear on 9% to 38% of native speakers' sentences, depending on the language.
- Italian double consonants and Portuguese nasal vowels are detected poorly, and Japanese pitch accent is not scored ([results/contrast_audit.md](https://github.com/moglearn/pronunciada/blob/main/results/contrast_audit.md)).
- There are no iOS, Android or WebAssembly builds.
- The default model needs ONNX Runtime 1.23 or newer and has been tested on the CPU only. On a GPU, Pronunciada loads the full 260 MB model.

## License

The code and most of these files are Apache-2.0. The Italian, Portuguese and Russian adapters (`adapters/it.npz`, `pt.npz`, `ru.npz`) were trained towards pronunciation dictionaries derived from Wiktionary and are CC BY-SA 4.0. ZIPA is CC BY 4.0 (Zhu et al., ACL 2025), and so is the modified copy of it in `zipa-small-crctc-500k/`. The corpora each file was fitted on are listed in [docs/LICENSING.md](https://github.com/moglearn/pronunciada/blob/main/docs/LICENSING.md).

Azure is a trademark of Microsoft. This project is not affiliated with or endorsed by Microsoft.

## Citation

See [CITATION.cff](https://github.com/moglearn/pronunciada/blob/main/CITATION.cff).
