# StemTrain

An experimental Python project that cuts separate song tracks into reusable audio clips, swaps selected sounds, and rebuilds a mix. A second module learns drum-hit timing and renders patterns with a supplied kit.

A **stem** is one separate track from a song, such as drums, bass, or vocals. Here, **aligned** means those tracks start at the same point in time. The file named `arranger.py` handles the cutting, placement, and mixing steps.

| Field | Detail |
| :--- | :--- |
| **Status** | Working Python research prototype with a synthetic demo. |
| **Inputs** | Separate, time-aligned WAV tracks and optional replacement sounds. |
| **Outputs** | Reusable clips, a list of when each clip plays, new tracks, and a combined mix. |
| **Repository** | Source, a synthetic demo, and verification scripts. |

## What the code does

`arranger.py` reads the separate tracks. It cuts isolated drum hits and vocal phrases at quiet gaps, then divides other material into loops of one musical bar. It saves each clip and records when that clip belongs in the song. That timing record allows it to rebuild the original mix or swap in a matching replacement sound. The code keeps a precise sample offset when a clip does not start exactly on the beat grid.

`patterns.py` represents each sixteenth-note step as a set of drum hits. It trains a small Transformer on short windows of these steps and uses a supplied kit to render new drum patterns.

`demo.py` creates a synthetic test fixture. `verify_demo.py` checks reconstruction, replacement behavior, timing, and mix consistency.

## Files and processing steps

1. `arranger.py extract` reads WAV tracks, converts them to 48 kHz stereo for processing, and writes clips plus `bank.json` and `events.json`. Those JSON files describe what clips exist and when they play.
2. `arranger.py render` follows that timing list. It can replace selected roles with new WAV sounds, then writes separate output tracks, a combined mix, and a report.
3. `patterns.py train` learns drum timing from one or more extracted projects and writes a PyTorch checkpoint.
4. `patterns.py generate` samples a new drum sequence, uses one-shot sounds from a kit, and passes the resulting timing list to the same mixing code.

```mermaid
flowchart LR
    A[Aligned WAV tracks] --> B[Extract clips]
    B --> C[Clip files and bank.json]
    B --> D[events.json timing]
    C --> E[Render mix]
    D --> E
    R[Optional replacement WAVs] --> E
    E --> F[Output tracks and mix.wav]
    D --> G[Train drum timing model]
    G --> H[Checkpoint]
    H --> I[Generate drum events]
    K[One-shot drum kit] --> I
    I --> E
```

## Synthetic demo chart

![Stacked bar chart of synthetic clip events in each of 16 bars](docs/synthetic-drum-events.svg)

This chart counts the clips found by `arranger.py extract` in the generated `demo.py` fixture: 64 kicks, 32 snares, 64 hats, and 16 bass loops, for 176 events. The first two bars omit snare by design. Rebuild it with `py -3 docs/build_synthetic_chart.py` using NumPy and SoundFile from `requirements.txt`.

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

Use fresh output paths for another run. The demo generates its own sounds.

## Input format

Provide aligned mono or stereo WAV stems that start on beat one at a constant 4/4 tempo. Use isolated `kick.wav`, `snare.wav`, `clap.wav`, `hat.wav`, `openhat.wav`, or `perc.wav` for drum hits. A mixed drum stem is processed as a loop. The reader converts audio to 48 kHz stereo with linear interpolation.

## Verification

The synthetic demo checks that clip extraction and rendering reconstruct the source arrangement within its expected tolerance, that replacement audio changes the intended role, and that exported stems and mix stay aligned. `verify_demo.py` also checks the generated drum sequence and its rendered audio.
