# Issue 12: one-syllable Mandarin tone

Research scripts behind `pronunciada/prosody/isolated.py` and `data/prosody/tone_zh_isolated.*`.
They work in `~/.cache/pronunciada/issue12/` and were run in this order:

1. `cv_pick.py`, `cv_pick2.py`: Common Voice 22.0 zh-CN one-character clips (CC0) from the
   `other.tsv` shards of the mirror in `bench/cv_build.py`; speaker-hash dev / test split.
2. `cut_aishell.py`: the last syllable of each local AISHELL-3 sentence (Apache-2.0) as a clip.
3. `capture2.py`: per clip, the shipped tone model's probabilities at the five register offsets and
   the pitch track around the syllable.
4. `head.py cv ...` (settings, speaker-grouped CV inside TRAIN), then `head.py test --model gb
   --iters 400 --leaves 31 --b 0.659` (frozen settings, held-out tests, writes `cap/head_gb.pkl`).
5. `export_head.py`: numpy export for the package.

Decision rules written before scoring: `results/prereg_issue12.md`. Results:
`results/issue12_single_syllable_tone.md`.
