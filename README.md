# StemTrain

An experimental, source-only Python pilot for extracting clips from aligned stems, substituting samples, rendering mixes, and learning a basic drum pattern. It is a research prototype, not a finished music generator.

| Field | Detail |
| :--- | :--- |
| **Status** | Pilot; generation quality and deployment are not validated. |
| **Inputs** | User-supplied, aligned WAV stems and a replacement kit. |
| **Outputs** | Clip bank, editable event timeline, rendered stems, and mix. |
| **Scope** | Source and synthetic demo only. No songs, sample packs, trained weights, or generated audio are included. |

## How it works

`arranger.py` reads aligned stems, segments isolated drum hits and vocal phrases at quiet gaps, splits other material into bar-length loops, and records placements in a clip bank and event timeline. Clip names include a content hash so identical clips can be reused. The timeline records a sixteenth-note step plus a sample offset, which lets the renderer preserve timing that does not land exactly on the grid. It can reconstruct the original arrangement or render it with role-matched replacement WAVs.

`patterns.py` encodes simultaneous drum hits as a six-bit mask per sixteenth-note step. It trains a small causal Transformer on 64-step windows and samples a new sequence from a supplied one-shot kit. The model does not plan song sections, choose pitched material, or synthesize vocals.

`demo.py` creates a synthetic test fixture. `verify_demo.py` checks reconstruction, replacement behavior, timing, and mix consistency.

## Data flow

1. `extract` reads WAV stems, converts them to 48 kHz stereo for processing, and writes a clip bank (`clips/`, `bank.json`) plus editable timeline (`events.json`).
2. `render` places clips according to the timeline. Optional role-matched WAVs replace selected clips. It writes per-role stems, a mix, and an arrangement report.
3. `patterns.py train` learns drum hit masks from one or more extracted projects and writes a PyTorch checkpoint.
4. `patterns.py generate` samples drum masks, binds available kit one-shots, and sends the new timeline through the same renderer.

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

## Verification and limits

The synthetic demo checks that clip extraction and rendering reconstruct the source arrangement within its expected tolerance, that replacement audio changes the intended role, and that exported stems and mix stay aligned. It is a functional check, not a listening test. The source does not include a pretrained checkpoint or evaluation of musical quality.

The segmentation assumes aligned stems and a steady 4/4 grid. Quiet-gap detection can join or split phrases unexpectedly, and bar loops do not infer musical structure. Replacement loops must match the original clip length. The model learns only drum event timing from the supplied projects. Use material you are permitted to process.
