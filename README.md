# ComfyUI PedalBoard

A ComfyUI custom-node pack that brings **guitar-pedal-style audio processing** into your workflows, built on [Pedalboard](https://github.com/spuhler/pedalboard) (Spotify's DSP plugin host), plus a set of tools that turn audio into images.

Every node works with ComfyUI's native `AUDIO` type (`{"waveform": tensor, "sample_rate": int}`) and lives under the **`audio/pedalboard`** node category.

## Requirements

- ComfyUI with the native `AUDIO` type (ComfyUI 1.0+)
- Python dependencies (see `requirements.txt`):

  | Package | Used for |
  |---|---|
  | `pedalboard` | All effect/DSP nodes (gates, compressors, EQ, delay, reverb, pitch, …) |
  | `librosa` | Optional — chromagram, mel spectrogram, time-stretch, silence trim (nodes fall back gracefully when missing) |
  | `matplotlib` | Rendering visualizations to images |
  | `Pillow` | Converting rendered figures to ComfyUI `IMAGE` tensors |
  | `numpy` | DSP glue code |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/cryptobeth69/ComfyUI_PedalBoard.git
pip install -r ComfyUI_PedalBoard/requirements.txt
# restart ComfyUI
```

## How mixing works

Every effect node exposes a `wet_dry_mix` slider (0–1, default **1.0**):

- **1.0** — fully processed (all wet)
- **0.0** — the original signal unchanged
- values in between cross-fade processed + original

Chains that contain multiple plugins (dynamics, guitar, filters, degrade) apply them **in a fixed order** inside one `Pedalboard`, then apply `wet_dry_mix` to the whole chain.

## Nodes

### 1. Pedalboard Dynamics

A full **dynamics chain**: optional noise gate → compressor → gain stage → brick-wall limiter, applied in that order.

| Parameter | Default | Range | What it does |
|---|---|---|---|
| `enable_gate` | off | | Turns on the noise gate |
| `gate_threshold_db` | −40 | −100…0 | Gate opens above this level |
| `gate_ratio` | 10 | 1…100 | Attenuation below threshold (harder = more gate-like) |
| `gate_attack_ms` / `gate_release_ms` | 1 / 100 | — | Gate envelope speeds |
| `enable_compressor` | **on** | | Turns on the compressor |
| `comp_threshold_db` | −20 | −60…0 | Gain reduction above this level |
| `comp_ratio` | 4 | 1…20 | Amount of reduction |
| `comp_attack_ms` / `comp_release_ms` | 5 / 100 | — | Compressor envelope speeds |
| `gain_db` | 0 | −24…24 | Make-up / trim gain |
| `enable_limiter` | **on** | | Brick-wall limiter |
| `limiter_threshold_db` | −1 | −12…0 | Ceiling (nothing passes above this) |
| `limiter_release_ms` | 50 | 1…500 | Limiter release |

Use it to tame peaks, even out levels, and protect loudness — the classic "clean up a rough recording" node.

### 2. Pedalboard Guitar

**Distortion / clipping / modulation** in a guitar-pedal style, applied in this order: distortion → clipping → chorus → phaser. Each section is independently toggleable.

| Section | Parameters |
|---|---|
| Distortion | `enable_distortion`, `distortion_drive_db` (20, 0–50) — overdrive amount |
| Clipping | `enable_clipping`, `clipping_threshold_db` (−6, −24…0) — soft-clip ceiling |
| Chorus | `enable_chorus`, `chorus_rate_hz` (1), `chorus_depth` (0.25), `chorus_mix` (0.5) |
| Phaser | `enable_phaser`, `phaser_rate_hz` (1), `phaser_depth` (0.5), `phaser_feedback` (0–0.95), `phaser_mix` (0.5) |

With everything off it's a pass-through — enable only the pedals you want, like flipping switches on a board.

### 3. Pedalboard Filters / EQ

A full **EQ rack**: high-pass, low-pass, a Moog-style ladder filter, low shelf, high shelf, and a peaking band. Each is independently toggleable; order in the chain is HP → LP → ladder → low shelf → high shelf → peak.

| Section | Parameters |
|---|---|
| High-pass | `enable_highpass`, `highpass_hz` (80, 20–2000) |
| Low-pass | `enable_lowpass`, `lowpass_hz` (12000, 500–20000) |
| Ladder | `enable_ladder`, `ladder_cutoff_hz` (1000), `ladder_resonance` (0–1), `ladder_mode` (LPF12 / HPF12 / BPF12 / LPF24 / HPF24 / BPF24) — resonant synth-style filtering |
| Low shelf | `enable_lowshelf`, `lowshelf_hz` (200), `lowshelf_gain_db` (−12…12) |
| High shelf | `enable_highshelf`, `highshelf_hz` (8000), `highshelf_gain_db` (−12…12) |
| Peak | `enable_peak`, `peak_hz` (1000), `peak_gain_db` (−12…12), `peak_q` (0.1–10) |

Useful for tone-shaping, removing rumble/hiss, or building synth-style resonant filters.

### 4. Pedalboard Echo

**Feedback delay** (the classic echo pedal).

| Parameter | Default | Range |
|---|---|---|
| `delay_seconds` | 0.3 | 0.01–2.0 |
| `feedback` | 0.35 | 0–0.95 (higher = more repeats) |
| `mix` | 0.35 | 0–1 (delay level inside the node) |

Stack several for multi-tap patterns, or push `feedback` high for infinite-tail effects.

### 5. Pedalboard Reverb

**Algorithmic reverb** — add space.

| Parameter | Default | Meaning |
|---|---|---|
| `room_size` | 0.4 | 0 = tiny booth, 1 = cathedral |
| `damping` | 0.5 | Darkens the tail (higher = duller) |
| `wet_level` | 0.25 | Reverb level inside the node |
| `dry_level` | 0.8 | Dry level inside the node |
| `width` | 1.0 | Stereo width of the reverb |

### 6. Pedalboard Spatial (Width + Enhancer)

**Stereo width + Haas enhancer**, implemented as mid/side processing:

- `stereo_width` (0–2, default 1.0) — scales the **side** channel: >1 widens, <1 narrows, 0 = mono.
- `enable_enhancer` + `enhancer_amount` (0–1) — a **Haas effect**: a short delayed copy (default `haas_ms` = 12) blended into the right channel for a pseudo-3D "enhanced" stereo image.
- `brightness_db` (−6…6) — optional high-shelf (6 kHz) lift/cut applied with the enhancer.
- Mono input is automatically duplicated to stereo.

### 7. Pedalboard Convolution (IR)

**Convolution reverb / any IR**: convolve the audio with an impulse response.

- `impulse_response` — connect an `AUDIO` IR (e.g. a short recording of a room's impulse).
- `impulse_response_path` — fallback: a file path to a WAV IR on disk.
- `convolution_mix` (0–1) — IR blend inside the node; `wet_dry_mix` — blend vs. the original.

If **no** IR is connected or the path is empty/missing, the audio passes through unchanged.

### 8. Pedalboard Pitch & Time

**Pitch shift, time-stretch, and reverse** in one node:

| Parameter | Default | Notes |
|---|---|---|
| `semitones` | 0 | −24…+24, fractional allowed (pedalboard `PitchShift`) |
| `time_stretch` | 1.0 | 0.25–4.0. With `keep_pitch` on, uses `librosa.effects.time_stretch` (pitch preserved); with it off, plain resampling (pitch follows speed) |
| `keep_pitch` | on | Requires `librosa` |
| `reverse` | off | Flips the waveform (applied before pitch/stretch) |

### 9. Pedalboard Fade & Trim

**Edit node**: fades and silence trimming.

| Parameter | Default | Notes |
|---|---|---|
| `fade_in_sec` | 0 | 0–10 s linear fade-in |
| `fade_out_sec` | 0 | 0–10 s linear fade-out |
| `trim_silence` | off | `librosa.effects.trim` removes leading/trailing silence |
| `trim_threshold_db` | −40 | "Silence" = below this level |
| `trim_padding_sec` | 0.05 | Keeps a small margin around the trimmed region |

### 10. Pedalboard Degrade

**Lo-fi / artifact stack** — deliberately make audio sound worse (chiptune, telephone, 8-bit vibes). Applied in this order when enabled:

| Section | Parameters | Effect |
|---|---|---|
| Bitcrush | `enable_bitcrush`, `bitcrush_bits` (8, 1–16) | Reduces bit depth — gritty 8-bit sound |
| Resample | `enable_resample`, `resample_target_sr` (16000, 8k–48k) | Down/up-samples; **output `sample_rate` is updated** to the target |
| MP3 | `enable_mp3`, `mp3_vbr_quality` (2.0, 0–9.9) | Encodes/decodes MP3 — higher value = more artifacts (0 = best) |
| GSM | `enable_gsm` | GSM full-rate voice codec — instant "phone call" sound |

### 11. Pedalboard Spectrogram / Visualizer

**Audio → IMAGE**: renders an audio visualization as a ComfyUI `IMAGE` (RGB, 0–1 float tensor) you can feed into any image node or preview.

| Parameter | Default | Options |
|---|---|---|
| `visualization` | Spectrogram (Linear) | `Spectrogram (Linear)` · `Spectrogram (Mel)` · `Waveform` · `Waveform + Spectrogram` · `Chromagram` (pitch-class content over time) · `RMS Envelope` (loudness over time) |
| `colormap` | magma | magma · inferno · viridis · plasma · gray · hot |
| `width` / `height` | 1024 × 400 | 256–2048 / 128–1024 |
| `title` | "Audio Visualization" | Rendered in the image |

Rendering goes through matplotlib (Agg backend) → PNG → PIL → tensor. `Chromagram`, `Spectrogram (Mel)`, and `Waveform + Spectrogram` need `librosa`; the others have numpy/matplotlib fallbacks.

## Notes & caveats

- **librosa is optional.** The pack checks for it at import time (`HAS_LIBROSA`). Without it: Chromagram / Mel / time-stretch-keep-pitch / silence-trim fall back or skip; everything else still works.
- **Length safety.** `apply_board_with_mix` trims processed and original to the shorter length before cross-fading, so effects that change length (resample, stretch) can't desync the mix.
- **Degrade + Resample** changes the output `sample_rate` — downstream nodes should read `sample_rate` from the AUDIO dict (as this pack does) rather than assuming a fixed rate.
- Nodes are **stateless** — each run builds a fresh `Pedalboard` from its parameters.
