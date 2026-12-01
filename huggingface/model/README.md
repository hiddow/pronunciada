---
license: other
license_name: apache-2.0-and-cc-by-sa-4.0
license_link: https://github.com/moglearn/pronunciada/blob/main/docs/LICENSING.md
library_name: pronunciada
pipeline_tag: audio-classification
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
  <img src="https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/banner-52mb.jpg" alt="Pronunciada: state-of-the-art pronunciation assessment in a 52 MB model." width="100%">
</p>

# Pronunciada

Open source · 10 languages · runs on the device

[Website](https://pronunciada.dev) · [GitHub](https://github.com/moglearn/pronunciada) · [PyPI](https://pypi.org/project/pronunciada/) · [Benchmarks](https://pronunciada.dev/benchmarks/)

Pronunciada listens to someone read a sentence and scores each sound, each word and the whole sentence. In 163 comparisons with Azure and four other systems on recordings of real learners, it was significantly better in 119 and significantly worse in none.

![Key figures: 119 significant wins and no significant loss against five other systems, 10 languages, a 52 MB model, 61 ms per sentence on a laptop CPU.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/key-figures-119.jpg)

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

The same recordings of language learners were scored by Pronunciada and by Microsoft Azure Pronunciation Assessment, OpenPronounce, Lingolix, TonePerfect and Chivox. Each system's scores were compared with the judgement of experts and teachers. A comparison is one system on one measure of one test. Of the 163 comparisons, Pronunciada is significantly better in 119, level in 44 and worse in none.

<br>

![Head-to-head with every system tested. Significantly ahead, no significant difference, significantly behind: OpenPronounce 37, 21, 0. Azure 22, 7, 0. OpenPronounce distilled 19, 8, 0. TonePerfect 14, 5, 0. Chivox 17, 1, 0. Lingolix 10, 2, 0.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/chart-headtohead-119.png)

<br>

Taken together, Pronunciada's overall score is significantly higher than every other system's. Each row compares the two on the tests both of them ran.

| Compared with | Languages | Pronunciada | Other system |
| --- | --- | ---: | ---: |
| OpenPronounce | English, Spanish, German, French, Italian | **0.845** | 0.674 |
| OpenPronounce distilled | English | **0.854** | 0.828 |
| Azure | English, Mandarin, Spanish | **0.788** | 0.681 |
| Lingolix | English, Spanish | **0.801** | 0.682 |
| TonePerfect | English, Mandarin, Spanish | **0.788** | 0.693 |
| Chivox | English, Mandarin | **0.808** | 0.676 |

Recordings of learners graded by experts are public for only a few languages. To cover all 10, Pronunciada was also compared with Azure, the cloud service most language-learning apps use, on 84 public tests with the same recordings and text given to both. Pronunciada is significantly better on 55 of them and Azure on none.

<details>
<summary>The 84 tests against Azure, language by language</summary>

<br>

![Head-to-head comparisons with Azure by language. Significantly ahead, no significant difference, significantly behind: English 14, 5, 0. Mandarin 7, 9, 0. Japanese 4, 2, 0. Spanish 4, 2, 0. French 5, 1, 0. German 6, 1, 0. Italian 4, 2, 0. Portuguese 4, 2, 0. Russian 4, 2, 0. Korean 3, 3, 0.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/chart-azure-q4.png)

<br>

One of those tests runs the same way in all 10 languages. A native recording is scored against a text in which one word was replaced by a word one sound away, and the system has to notice the mismatch. Pronunciada notices it more often than Azure in every language, from 0.914 against 0.909 in Russian to 0.995 against 0.942 in Spanish.

</details>

The [benchmark page](https://pronunciada.dev/benchmarks/) has every test on real learner speech with its confidence interval. It also says what the tests do not show. The [scoreboard](https://github.com/moglearn/pronunciada/blob/main/results/SCOREBOARD.md) has the 84 tests against Azure, which was called through its REST API (region `westus`) in November 2026 and was not tuned on any of this data.

## On the device

Pronunciada runs on the device. No server is involved and the recording never leaves it. The table compares it with OpenPronounce, the other open system tested, on the same laptop.

| | Size on disk | Memory | Time per sentence |
| --- | ---: | ---: | ---: |
| **Pronunciada** | **90 MB** | **0.33 GB** | **61 ms** |
| OpenPronounce distilled | 396 MB | 1.43 GB | 131 ms |
| OpenPronounce | 2,603 MB | 3.88 GB | 707 ms |

Size on disk is everything a system loads. For Pronunciada that is the 52 MB speech model and what Pronunciada adds around it. Times are for the first 200 speechocean762 test sentences, 3.4 seconds long on average, on an Apple M3 Pro with four CPU threads.

- With one CPU thread the same sentences take 126 ms.
- An 11-second recording took half a second in a phone's browser.
- A request to Azure for a nine-second sentence took 2.34 seconds. Pronunciada scored a sentence of that length in 0.36 seconds on one CPU thread.
- The 52 MB model is a compressed copy of the 260 MB ZIPA model and scores the same, 0.831 against 0.830 ([how it was made and tested](https://github.com/moglearn/pronunciada/blob/main/results/small_model_2026-11-29.md)).

## How it works

![How it works. Audio goes to the ZIPA speech model, which is frozen, then through Pronunciada's adapter, lattice scoring and calibration to the scores. The text goes through a lexicon into the lattice scoring, and prosody heads read from ZIPA into the calibration.](https://raw.githubusercontent.com/moglearn/pronunciada/main/docs/assets/pipeline-line.jpg)

<br>

Pronunciada does not retrain a speech model. [ZIPA](https://github.com/lingjzhu/zipa), an open phone recognizer, is used exactly as released for all 10 languages. It listens to the recording and reports the sounds it hears. It never sees the text.

Everything Pronunciada adds sits around ZIPA and comes to 36 MB. A dictionary and the sound rules of each language turn the text into the sounds a speaker should produce. A small adapter corrects ZIPA's habits in each language. For every expected sound, the scorer weighs three explanations: it was said, it was replaced by another sound, or it was dropped. Calibration models fitted on expert-scored speech turn that evidence into the probabilities you get back. Separate small models read tone, stress and length from ZIPA's inner layers.

<details>
<summary><b>Our breakthroughs</b></summary>
<br>

1. **The speech model is never retrained.** ZIPA runs exactly as its authors released it and the same weights serve all 10 languages. On the overall test of real learner speech it scores 0.621 on its own and 0.831 with Pronunciada around it.
2. **The text side runs on rules.** A dictionary and the sound rules of each language say which sounds a sentence calls for and which alternatives a native speaker may use. No neural network is involved, so every expected sound can be traced to a dictionary entry or a rule.
3. **Every sound gets three explanations.** The standard method only asks how well the expected sound fits. Pronunciada also asks whether another sound fits better and whether the sound is missing. The 0.621 above is ZIPA with the standard method.
4. **Known mistakes are planted in native speech.** Recordings of learners marked by experts exist for only a few languages. For the other languages a native recording is scored against a text with one word changed, so the place of the mistake is known. That made it possible to fit and test all 10 languages.
5. **Tone and stress come from a model that has no symbols for them.** ZIPA only writes down sounds. Small models read tone, stress and length from its inner layers and from the pitch of the voice.
6. **The model shrank to a fifth of its size and kept its scores.** The 260 MB speech model is stored in 52 MB by keeping its weights in 4 and 8 bits. The overall score is 0.831 for the small model and 0.830 for the full one.

</details>

The design is described in [docs/DESIGN.md](https://github.com/moglearn/pronunciada/blob/main/docs/DESIGN.md).

## Limitations

- The text being read is required. For free speech, transcribe first and pass the transcript.
- The tests on recordings of real learners cover 6 of the 10 languages: English, Mandarin, Spanish, German, French and Italian. For Japanese, Korean, Portuguese and Russian the evidence is native speech with altered text and Common Voice recordings judged by volunteers.
- The benchmarks compare complete pronunciation-assessment systems: libraries, apps and cloud services. Research models built for a single task were not run, and neither were other commercial services such as SpeechSuper, Speechace and ELSA.
- A native English speaker's words are marked down a little more often than by Azure. 2.7% of them score below 0.6 and Azure's figure is 2.2%. The difference is not statistically significant.
- Coaching tips still appear on 9% to 38% of native speakers' sentences. The share depends on the language.
- Italian double consonants and Portuguese nasal vowels are detected poorly, and Japanese pitch accent is not scored ([results/contrast_audit.md](https://github.com/moglearn/pronunciada/blob/main/results/contrast_audit.md)).
- There are no packaged iOS or Android libraries yet. The C++ core has been run on macOS and in desktop and phone browsers.
- The default model needs ONNX Runtime 1.23 or newer and has been tested on the CPU only. On a GPU, Pronunciada loads the full 260 MB model.

## License

The code and most of these files are Apache-2.0. The Italian, Portuguese and Russian adapters (`adapters/it.npz`, `pt.npz`, `ru.npz`) were trained towards pronunciation dictionaries derived from Wiktionary and are CC BY-SA 4.0. ZIPA is CC BY 4.0 (Zhu et al., ACL 2025), and so is the modified copy of it in `zipa-small-crctc-500k/`. The corpora each file was fitted on are listed in [docs/LICENSING.md](https://github.com/moglearn/pronunciada/blob/main/docs/LICENSING.md).

Azure is a trademark of Microsoft. This project is not affiliated with or endorsed by Microsoft.

## Citation

See [CITATION.cff](https://github.com/moglearn/pronunciada/blob/main/CITATION.cff).
