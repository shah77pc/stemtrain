![StemTrain project overview](assets/project-panel.png)

# StemTrain

An experimental, source-only Python pilot for extracting clips from aligned stems, substituting samples, rendering mixes, and learning a basic drum pattern. It is a research prototype, not a finished music generator.

| Field | Detail |
| :--- | :--- |
| **Status** | Pilot; generation quality and deployment are not validated. |
| **Inputs** | User-supplied, aligned WAV stems and a replacement kit. |
| **Outputs** | Clip bank, editable event timeline, rendered stems, and mix. |
| **Scope of this repository** | Four source files, a synthetic demo generator, and a verification script. No songs, samples, trained weights, or generated audio are published. |

## How it works

`arranger.py` reads aligned stems, segments isolated drum hits and vocal phrases at quiet gaps, splits other material into bar-length loops, and records placements in a clip bank and event timeline. It can reconstruct the original arrangement or render it with role-matched replacement WAVs.

`patterns.py` trains a small causal Transformer on 16th-note drum-hit masks from an extracted project. Generation draws from a supplied drum kit. The model does not plan song sections, choose pitched material, or synthesize vocals.

`demo.py` creates a synthetic test fixture. `verify_demo.py` checks reconstruction, replacement behavior, timing, and mix consistency.

## Run the synthetic demo

Install Python with the packages in `requirements.txt`, then run these commands from the repository root:

```powershell
py -3 -m pip install -r requirements.txt
py -3 demo.py
py -3 arranger.py extract demo/input demo/project --bpm 120
py -3 arranger.py render demo/project demo/rebuilt
py -3 arranger.py render demo/project demo/swapped --replacements demo/kit
py -3 patterns.py train demo/verified.pt demo/project --epochs 1 --device cpu
py -3 patterns.py generate demo/verified.pt demo/kit demo/result --bars 8 --bpm 120 --seed 42
py -3 verify_demo.py
```

Use fresh output paths for another run. The demo generates its own sounds; no external audio is required.

## Real input constraints

Provide aligned mono or stereo WAV stems that start on beat one at a constant 4/4 tempo. Use isolated `kick.wav`, `snare.wav`, `clap.wav`, `hat.wav`, `openhat.wav`, or `perc.wav` for drum hits. A mixed drum stem is treated as a loop. The simple linear resampler is intended for previews. See the code before processing important source material.

## Provenance

This public copy was curated from a local user-directed prototype. Only reviewed source and documentation are included. Third-party songs, sample packs, generated audio, local model checkpoints, and machine-specific paths remain outside this repository. No license is asserted for external audio or samples.
