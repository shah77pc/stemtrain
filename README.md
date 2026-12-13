# StemTrain

An experimental Python project that cuts separate song tracks into reusable audio clips, swaps selected sounds, and rebuilds a mix. A separate experiment learns the timing of drum hits. This is a prototype, not a finished music generator.

A **stem** is one separate track from a song, such as drums, bass, or vocals. Here, **aligned** means those tracks start at the same point in time. The file named `arranger.py` handles the cutting, placement, and mixing steps; it does not compose a full song.

| Field | Detail |
| :--- | :--- |
| **Status** | Pilot; generation quality and deployment are not validated. |
| **Inputs** | Separate, time-aligned WAV tracks and optional replacement sounds. |
| **Outputs** | Reusable clips, a list of when each clip plays, new tracks, and a combined mix. |
| **Scope** | Source and synthetic demo only. No songs, sample packs, trained weights, or generated audio are included. |

## What the code does

`arranger.py` reads the separate tracks. It cuts isolated drum hits and vocal phrases at quiet gaps, then divides other material into loops of one musical bar. It saves each clip and records when that clip belongs in the song. That timing record allows it to rebuild the original mix or swap in a matching replacement sound. The code keeps a precise sample offset when a clip does not start exactly on the beat grid.

`patterns.py` represents each sixteenth-note step as a set of drum hits. It trains a small Transformer on short windows of these steps and uses a supplied kit to render new drum patterns. This model is experimental. It does not plan song sections, choose melodies, or synthesize vocals.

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

This chart counts the clips found by `arranger.py extract` in the generated `demo.py` fixture: 64 kicks, 32 snares, 64 hats, and 16 bass loops, for 176 events. The first two bars omit snare by design. It shows the timing data the code extracted; it is not a measure of musical quality. Rebuild it with `py -3 docs/build_synthetic_chart.py` using NumPy and SoundFile from `requirements.txt`.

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
