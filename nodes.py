import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
from pathlib import Path

from pedalboard import (
    Pedalboard,
    Chorus, Distortion, Phaser, Clipping,
    Compressor, Gain, Limiter, NoiseGate,
    HighpassFilter, LowpassFilter, LadderFilter,
    HighShelfFilter, LowShelfFilter, PeakFilter,
    Delay, Reverb, Convolution,
    PitchShift,
    Bitcrush, Resample, MP3Compressor, GSMFullRateCompressor
)

try:
    import librosa
    import librosa.display
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def audio_to_numpy(audio):
    waveform = audio["waveform"]
    sr = audio["sample_rate"]
    if waveform.dim() == 3:
        waveform = waveform[0]
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    return waveform.cpu().numpy().astype(np.float32), int(sr)


def numpy_to_audio(audio_np, sr):
    if audio_np.ndim == 1:
        audio_np = audio_np[np.newaxis, :]
    tensor = torch.from_numpy(audio_np).float().unsqueeze(0)
    return {"waveform": tensor, "sample_rate": sr}


def apply_board_with_mix(audio, board, wet_dry_mix=1.0):
    original, sr = audio_to_numpy(audio)
    if len(board) == 0:
        return audio, original, sr

    processed = board(original, sr)

    if processed.ndim == 1 and original.ndim == 2:
        processed = processed[np.newaxis, :]
    if original.ndim == 1 and processed.ndim == 2:
        original = original[np.newaxis, :]

    min_len = min(processed.shape[-1], original.shape[-1])
    processed = processed[..., :min_len]
    original = original[..., :min_len]

    mix = float(np.clip(wet_dry_mix, 0.0, 1.0))
    mixed = processed * mix + original * (1.0 - mix)
    return numpy_to_audio(mixed, sr), mixed, sr


def make_visualization(y, sr, viz_type="Spectrogram (Linear)", title="Audio Visualization",
                       width=1024, height=400, cmap="magma"):
    if y.ndim > 1:
        y_mono = np.mean(y, axis=0)
    else:
        y_mono = y

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    fig.patch.set_facecolor("#121212")
    ax.set_facecolor("#121212")

    if viz_type == "Waveform":
        times = np.linspace(0, len(y_mono) / sr, len(y_mono))
        ax.plot(times, y_mono, color="#00e5ff", linewidth=0.8)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("Time (s)", color="white")
        ax.set_ylabel("Amplitude", color="white")

    elif viz_type == "RMS Envelope":
        frame_length = 2048
        hop = 512
        rms = librosa.feature.rms(y=y_mono, frame_length=frame_length, hop_length=hop)[0] if HAS_LIBROSA else np.sqrt(np.convolve(y_mono**2, np.ones(frame_length)/frame_length, mode="same"))
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop) if HAS_LIBROSA else np.linspace(0, len(y_mono)/sr, len(rms))
        ax.fill_between(times, rms, color="#00e5ff", alpha=0.7)
        ax.set_xlabel("Time (s)", color="white")
        ax.set_ylabel("RMS", color="white")

    elif viz_type == "Chromagram" and HAS_LIBROSA:
        C = librosa.feature.chroma_cqt(y=y_mono, sr=sr)
        img = librosa.display.specshow(C, x_axis="time", y_axis="chroma", ax=ax, cmap=cmap)
        fig.colorbar(img, ax=ax)

    elif viz_type == "Spectrogram (Mel)" and HAS_LIBROSA:
        S = librosa.feature.melspectrogram(y=y_mono, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap=cmap)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")

    elif viz_type == "Waveform + Spectrogram" and HAS_LIBROSA:
        plt.close(fig)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(width / 100, height / 100), dpi=100,
                                       gridspec_kw={"height_ratios": [1, 2]})
        fig.patch.set_facecolor("#121212")
        for a in (ax1, ax2):
            a.set_facecolor("#121212")

        times = np.linspace(0, len(y_mono) / sr, len(y_mono))
        ax1.plot(times, y_mono, color="#00e5ff", linewidth=0.7)
        ax1.set_ylim(-1.05, 1.05)
        ax1.set_title("Waveform", color="white", fontsize=10)
        ax1.tick_params(colors="white")

        S = np.abs(librosa.stft(y_mono, n_fft=2048, hop_length=512))
        S_db = librosa.amplitude_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_db, sr=sr, hop_length=512, x_axis="time", y_axis="hz", ax=ax2, cmap=cmap)
        ax2.set_title("Spectrogram", color="white", fontsize=10)
        fig.colorbar(img, ax=ax2, format="%+2.0f dB")
        ax2.tick_params(colors="white")

    else:  # Default: Linear Spectrogram
        if HAS_LIBROSA:
            S = np.abs(librosa.stft(y_mono, n_fft=2048, hop_length=512))
            S_db = librosa.amplitude_to_db(S, ref=np.max)
            img = librosa.display.specshow(S_db, sr=sr, hop_length=512, x_axis="time", y_axis="hz", ax=ax, cmap=cmap)
            fig.colorbar(img, ax=ax, format="%+2.0f dB")
        else:
            ax.specgram(y_mono, NFFT=2048, Fs=sr, noverlap=512, cmap=cmap)

    if viz_type != "Waveform + Spectrogram":
        ax.set_title(title, color="white", fontsize=12)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("white")

    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    buf.seek(0)

    pil = Image.open(buf).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.array(pil).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


# ------------------------------------------------------------------
# 1. Dynamics
# ------------------------------------------------------------------
class PedalboardDynamics:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "enable_gate": ("BOOLEAN", {"default": False}),
                "gate_threshold_db": ("FLOAT", {"default": -40.0, "min": -100.0, "max": 0.0, "step": 0.5, "display": "slider"}),
                "gate_ratio": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 100.0, "step": 0.5, "display": "slider"}),
                "gate_attack_ms": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 100.0, "step": 0.1, "display": "slider"}),
                "gate_release_ms": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 2000.0, "step": 1.0, "display": "slider"}),
                "enable_compressor": ("BOOLEAN", {"default": True}),
                "comp_threshold_db": ("FLOAT", {"default": -20.0, "min": -60.0, "max": 0.0, "step": 0.5, "display": "slider"}),
                "comp_ratio": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 20.0, "step": 0.1, "display": "slider"}),
                "comp_attack_ms": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 200.0, "step": 0.1, "display": "slider"}),
                "comp_release_ms": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 2000.0, "step": 1.0, "display": "slider"}),
                "gain_db": ("FLOAT", {"default": 0.0, "min": -24.0, "max": 24.0, "step": 0.1, "display": "slider"}),
                "enable_limiter": ("BOOLEAN", {"default": True}),
                "limiter_threshold_db": ("FLOAT", {"default": -1.0, "min": -12.0, "max": 0.0, "step": 0.1, "display": "slider"}),
                "limiter_release_ms": ("FLOAT", {"default": 50.0, "min": 1.0, "max": 500.0, "step": 1.0, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, **kw):
        plugins = []
        if kw.get("enable_gate"):
            plugins.append(NoiseGate(threshold_db=kw["gate_threshold_db"], ratio=kw["gate_ratio"],
                                     attack_ms=kw["gate_attack_ms"], release_ms=kw["gate_release_ms"]))
        if kw.get("enable_compressor"):
            plugins.append(Compressor(threshold_db=kw["comp_threshold_db"], ratio=kw["comp_ratio"],
                                      attack_ms=kw["comp_attack_ms"], release_ms=kw["comp_release_ms"]))
        if abs(kw.get("gain_db", 0.0)) > 0.01:
            plugins.append(Gain(gain_db=kw["gain_db"]))
        if kw.get("enable_limiter"):
            plugins.append(Limiter(threshold_db=kw["limiter_threshold_db"], release_ms=kw["limiter_release_ms"]))
        out_audio, _, _ = apply_board_with_mix(audio, Pedalboard(plugins), wet_dry_mix)
        return (out_audio,)


# ------------------------------------------------------------------
# 2. Guitar
# ------------------------------------------------------------------
class PedalboardGuitar:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "enable_distortion": ("BOOLEAN", {"default": False}),
                "distortion_drive_db": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 50.0, "step": 0.5, "display": "slider"}),
                "enable_clipping": ("BOOLEAN", {"default": False}),
                "clipping_threshold_db": ("FLOAT", {"default": -6.0, "min": -24.0, "max": 0.0, "step": 0.5, "display": "slider"}),
                "enable_chorus": ("BOOLEAN", {"default": False}),
                "chorus_rate_hz": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1, "display": "slider"}),
                "chorus_depth": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "chorus_mix": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "enable_phaser": ("BOOLEAN", {"default": False}),
                "phaser_rate_hz": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1, "display": "slider"}),
                "phaser_depth": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "phaser_feedback": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.01, "display": "slider"}),
                "phaser_mix": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, **kw):
        plugins = []
        if kw.get("enable_distortion"):
            plugins.append(Distortion(drive_db=kw["distortion_drive_db"]))
        if kw.get("enable_clipping"):
            plugins.append(Clipping(threshold_db=kw["clipping_threshold_db"]))
        if kw.get("enable_chorus"):
            plugins.append(Chorus(rate_hz=kw["chorus_rate_hz"], depth=kw["chorus_depth"], mix=kw["chorus_mix"]))
        if kw.get("enable_phaser"):
            plugins.append(Phaser(rate_hz=kw["phaser_rate_hz"], depth=kw["phaser_depth"],
                                  feedback=kw["phaser_feedback"], mix=kw["phaser_mix"]))
        out_audio, _, _ = apply_board_with_mix(audio, Pedalboard(plugins), wet_dry_mix)
        return (out_audio,)


# ------------------------------------------------------------------
# 3. Filters / EQ
# ------------------------------------------------------------------
class PedalboardFilters:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "enable_highpass": ("BOOLEAN", {"default": False}),
                "highpass_hz": ("FLOAT", {"default": 80.0, "min": 20.0, "max": 2000.0, "step": 1.0, "display": "slider"}),
                "enable_lowpass": ("BOOLEAN", {"default": False}),
                "lowpass_hz": ("FLOAT", {"default": 12000.0, "min": 500.0, "max": 20000.0, "step": 10.0, "display": "slider"}),
                "enable_ladder": ("BOOLEAN", {"default": False}),
                "ladder_cutoff_hz": ("FLOAT", {"default": 1000.0, "min": 20.0, "max": 20000.0, "step": 10.0, "display": "slider"}),
                "ladder_resonance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "ladder_mode": (["LPF12", "HPF12", "BPF12", "LPF24", "HPF24", "BPF24"], {"default": "LPF12"}),
                "enable_lowshelf": ("BOOLEAN", {"default": False}),
                "lowshelf_hz": ("FLOAT", {"default": 200.0, "min": 20.0, "max": 1000.0, "step": 1.0, "display": "slider"}),
                "lowshelf_gain_db": ("FLOAT", {"default": 0.0, "min": -12.0, "max": 12.0, "step": 0.1, "display": "slider"}),
                "enable_highshelf": ("BOOLEAN", {"default": False}),
                "highshelf_hz": ("FLOAT", {"default": 8000.0, "min": 1000.0, "max": 16000.0, "step": 10.0, "display": "slider"}),
                "highshelf_gain_db": ("FLOAT", {"default": 0.0, "min": -12.0, "max": 12.0, "step": 0.1, "display": "slider"}),
                "enable_peak": ("BOOLEAN", {"default": False}),
                "peak_hz": ("FLOAT", {"default": 1000.0, "min": 100.0, "max": 10000.0, "step": 10.0, "display": "slider"}),
                "peak_gain_db": ("FLOAT", {"default": 0.0, "min": -12.0, "max": 12.0, "step": 0.1, "display": "slider"}),
                "peak_q": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, **kw):
        plugins = []
        if kw.get("enable_highpass"):
            plugins.append(HighpassFilter(cutoff_frequency_hz=kw["highpass_hz"]))
        if kw.get("enable_lowpass"):
            plugins.append(LowpassFilter(cutoff_frequency_hz=kw["lowpass_hz"]))
        if kw.get("enable_ladder"):
            mode_map = {
                "LPF12": LadderFilter.Mode.LPF12, "HPF12": LadderFilter.Mode.HPF12,
                "BPF12": LadderFilter.Mode.BPF12, "LPF24": LadderFilter.Mode.LPF24,
                "HPF24": LadderFilter.Mode.HPF24, "BPF24": LadderFilter.Mode.BPF24,
            }
            plugins.append(LadderFilter(mode=mode_map[kw["ladder_mode"]],
                                        cutoff_hz=kw["ladder_cutoff_hz"],
                                        resonance=kw["ladder_resonance"]))
        if kw.get("enable_lowshelf"):
            plugins.append(LowShelfFilter(cutoff_frequency_hz=kw["lowshelf_hz"], gain_db=kw["lowshelf_gain_db"]))
        if kw.get("enable_highshelf"):
            plugins.append(HighShelfFilter(cutoff_frequency_hz=kw["highshelf_hz"], gain_db=kw["highshelf_gain_db"]))
        if kw.get("enable_peak"):
            plugins.append(PeakFilter(cutoff_frequency_hz=kw["peak_hz"], gain_db=kw["peak_gain_db"], q=kw["peak_q"]))
        out_audio, _, _ = apply_board_with_mix(audio, Pedalboard(plugins), wet_dry_mix)
        return (out_audio,)


# ------------------------------------------------------------------
# 4. Echo
# ------------------------------------------------------------------
class PedalboardEcho:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "delay_seconds": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 2.0, "step": 0.01, "display": "slider"}),
                "feedback": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 0.95, "step": 0.01, "display": "slider"}),
                "mix": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, delay_seconds=0.3, feedback=0.35, mix=0.35):
        board = Pedalboard([Delay(delay_seconds=delay_seconds, feedback=feedback, mix=mix)])
        out_audio, _, _ = apply_board_with_mix(audio, board, wet_dry_mix)
        return (out_audio,)


# ------------------------------------------------------------------
# 5. Reverb
# ------------------------------------------------------------------
class PedalboardReverb:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "room_size": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "damping": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "wet_level": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "dry_level": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "width": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, room_size=0.4, damping=0.5, wet_level=0.25, dry_level=0.8, width=1.0):
        board = Pedalboard([Reverb(room_size=room_size, damping=damping, wet_level=wet_level,
                                   dry_level=dry_level, width=width)])
        out_audio, _, _ = apply_board_with_mix(audio, board, wet_dry_mix)
        return (out_audio,)


# ------------------------------------------------------------------
# 6. Spatial (Width + Enhancer)
# ------------------------------------------------------------------
class PedalboardSpatial:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "stereo_width": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01, "display": "slider",
                                           "tooltip": "1.0 = normal, >1 wider, <1 narrower"}),
                "enable_enhancer": ("BOOLEAN", {"default": False}),
                "enhancer_amount": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "haas_ms": ("FLOAT", {"default": 12.0, "min": 2.0, "max": 30.0, "step": 0.5, "display": "slider"}),
                "brightness_db": ("FLOAT", {"default": 2.0, "min": -6.0, "max": 6.0, "step": 0.1, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, stereo_width=1.0, enable_enhancer=False,
                enhancer_amount=0.4, haas_ms=12.0, brightness_db=2.0):
        y, sr = audio_to_numpy(audio)

        # Force stereo
        if y.ndim == 1:
            y = np.stack([y, y])
        elif y.shape[0] == 1:
            y = np.concatenate([y, y], axis=0)

        # Mid-Side width
        mid = (y[0] + y[1]) * 0.5
        side = (y[0] - y[1]) * 0.5
        side *= stereo_width
        left = mid + side
        right = mid - side
        y = np.stack([left, right])

        if enable_enhancer and enhancer_amount > 0.01:
            # Haas short delay on one side
            delay_samples = int(sr * haas_ms / 1000.0)
            right_delayed = np.pad(y[1], (delay_samples, 0))[:y.shape[1]]
            y[1] = y[1] * (1 - enhancer_amount * 0.6) + right_delayed * (enhancer_amount * 0.6)

            # Slight brightness
            if abs(brightness_db) > 0.01:
                board = Pedalboard([HighShelfFilter(cutoff_frequency_hz=6000, gain_db=brightness_db * enhancer_amount)])
                y = board(y, sr)

        # Wet/dry
        original, _ = audio_to_numpy(audio)
        if original.ndim == 1:
            original = np.stack([original, original])
        min_len = min(y.shape[-1], original.shape[-1])
        y = y[..., :min_len]
        original = original[..., :min_len]
        mix = float(np.clip(wet_dry_mix, 0.0, 1.0))
        y = y * mix + original * (1.0 - mix)

        return (numpy_to_audio(y, sr),)


# ------------------------------------------------------------------
# 7. Convolution
# ------------------------------------------------------------------
class PedalboardConvolution:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "impulse_response": ("AUDIO",),
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "impulse_response_path": ("STRING", {"default": "", "tooltip": "Fallback path if no AUDIO IR connected"}),
                "convolution_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, impulse_response=None, wet_dry_mix=1.0,
                impulse_response_path="", convolution_mix=1.0):
        ir_data = None
        if impulse_response is not None:
            ir_np, _ = audio_to_numpy(impulse_response)
            if ir_np.ndim > 1:
                ir_np = np.mean(ir_np, axis=0)
            ir_data = ir_np
        else:
            path = impulse_response_path.strip()
            if path and Path(path).exists():
                ir_data = path

        if ir_data is None:
            return (audio,)

        board = Pedalboard([Convolution(ir_data, mix=convolution_mix)])
        out_audio, _, _ = apply_board_with_mix(audio, board, wet_dry_mix)
        return (out_audio,)


# ------------------------------------------------------------------
# 8. Pitch & Time
# ------------------------------------------------------------------
class PedalboardPitchTime:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "semitones": ("FLOAT", {"default": 0.0, "min": -24.0, "max": 24.0, "step": 0.1, "display": "slider"}),
                "time_stretch": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01, "display": "slider",
                                           "tooltip": "1.0 = original speed, 2.0 = twice as fast"}),
                "keep_pitch": ("BOOLEAN", {"default": True}),
                "reverse": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, semitones=0.0, time_stretch=1.0, keep_pitch=True, reverse=False):
        y, sr = audio_to_numpy(audio)
        original = y.copy()

        # Reverse
        if reverse:
            y = np.flip(y, axis=-1)

        # Time stretch
        if abs(time_stretch - 1.0) > 0.01 and HAS_LIBROSA:
            if y.ndim == 1:
                if keep_pitch:
                    y = librosa.effects.time_stretch(y, rate=time_stretch)
                else:
                    new_len = int(len(y) / time_stretch)
                    y = np.interp(np.linspace(0, len(y), new_len), np.arange(len(y)), y)
            else:
                stretched = []
                for ch in y:
                    if keep_pitch:
                        stretched.append(librosa.effects.time_stretch(ch, rate=time_stretch))
                    else:
                        new_len = int(len(ch) / time_stretch)
                        stretched.append(np.interp(np.linspace(0, len(ch), new_len), np.arange(len(ch)), ch))
                y = np.stack(stretched)

        # Pitch shift
        if abs(semitones) > 0.01:
            board = Pedalboard([PitchShift(semitones=semitones)])
            y = board(y, sr)

        # Wet/dry (handle length differences)
        min_len = min(y.shape[-1], original.shape[-1])
        y = y[..., :min_len]
        original = original[..., :min_len]
        mix = float(np.clip(wet_dry_mix, 0.0, 1.0))
        y = y * mix + original * (1.0 - mix)

        return (numpy_to_audio(y, sr),)


# ------------------------------------------------------------------
# 9. Fade & Trim
# ------------------------------------------------------------------
class PedalboardFadeTrim:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "fade_in_sec": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01, "display": "slider"}),
                "fade_out_sec": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01, "display": "slider"}),
                "trim_silence": ("BOOLEAN", {"default": False}),
                "trim_threshold_db": ("FLOAT", {"default": -40.0, "min": -80.0, "max": -10.0, "step": 1.0, "display": "slider"}),
                "trim_padding_sec": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, fade_in_sec=0.0, fade_out_sec=0.0,
                trim_silence=False, trim_threshold_db=-40.0, trim_padding_sec=0.05):
        y, sr = audio_to_numpy(audio)

        # Trim silence
        if trim_silence and HAS_LIBROSA:
            y_trimmed, _ = librosa.effects.trim(y, top_db=-trim_threshold_db)
            pad = int(trim_padding_sec * sr)
            y = np.pad(y_trimmed, ((0, 0), (pad, pad)) if y.ndim > 1 else (pad, pad))

        # Fades
        n = y.shape[-1]
        if fade_in_sec > 0:
            fade_samples = min(int(fade_in_sec * sr), n)
            fade = np.linspace(0.0, 1.0, fade_samples)
            if y.ndim == 1:
                y[:fade_samples] *= fade
            else:
                y[:, :fade_samples] *= fade
        if fade_out_sec > 0:
            fade_samples = min(int(fade_out_sec * sr), n)
            fade = np.linspace(1.0, 0.0, fade_samples)
            if y.ndim == 1:
                y[-fade_samples:] *= fade
            else:
                y[:, -fade_samples:] *= fade

        return (numpy_to_audio(y, sr),)


# ------------------------------------------------------------------
# 10. Degrade
# ------------------------------------------------------------------
class PedalboardDegrade:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "wet_dry_mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "enable_bitcrush": ("BOOLEAN", {"default": False}),
                "bitcrush_bits": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 16.0, "step": 0.5, "display": "slider"}),
                "enable_resample": ("BOOLEAN", {"default": False}),
                "resample_target_sr": ("INT", {"default": 16000, "min": 8000, "max": 48000, "step": 100}),
                "enable_mp3": ("BOOLEAN", {"default": False}),
                "mp3_vbr_quality": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 9.9, "step": 0.1, "display": "slider"}),
                "enable_gsm": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, wet_dry_mix=1.0, **kw):
        plugins = []
        if kw.get("enable_bitcrush"):
            plugins.append(Bitcrush(bit_depth=kw["bitcrush_bits"]))
        if kw.get("enable_resample"):
            plugins.append(Resample(target_sample_rate=kw["resample_target_sr"]))
        if kw.get("enable_mp3"):
            plugins.append(MP3Compressor(vbr_quality=kw["mp3_vbr_quality"]))
        if kw.get("enable_gsm"):
            plugins.append(GSMFullRateCompressor())

        out_audio, _, _ = apply_board_with_mix(audio, Pedalboard(plugins), wet_dry_mix)
        if kw.get("enable_resample"):
            out_audio["sample_rate"] = kw["resample_target_sr"]
        return (out_audio,)


# ------------------------------------------------------------------
# 11. Spectrogram (multiple types)
# ------------------------------------------------------------------
class PedalboardSpectrogram:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO",)},
            "optional": {
                "visualization": ([
                    "Spectrogram (Linear)",
                    "Spectrogram (Mel)",
                    "Waveform",
                    "Waveform + Spectrogram",
                    "Chromagram",
                    "RMS Envelope"
                ], {"default": "Spectrogram (Linear)"}),
                "colormap": (["magma", "inferno", "viridis", "plasma", "gray", "hot"], {"default": "magma"}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 400, "min": 128, "max": 1024, "step": 32}),
                "title": ("STRING", {"default": "Audio Visualization"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "process"
    CATEGORY = "audio/pedalboard"

    def process(self, audio, visualization="Spectrogram (Linear)", colormap="magma",
                width=1024, height=400, title="Audio Visualization"):
        y, sr = audio_to_numpy(audio)
        return (make_visualization(y, sr, viz_type=visualization, title=title,
                                   width=width, height=height, cmap=colormap),)


# ------------------------------------------------------------------
# Register
# ------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "PedalboardDynamics": PedalboardDynamics,
    "PedalboardGuitar": PedalboardGuitar,
    "PedalboardFilters": PedalboardFilters,
    "PedalboardEcho": PedalboardEcho,
    "PedalboardReverb": PedalboardReverb,
    "PedalboardSpatial": PedalboardSpatial,
    "PedalboardConvolution": PedalboardConvolution,
    "PedalboardPitchTime": PedalboardPitchTime,
    "PedalboardFadeTrim": PedalboardFadeTrim,
    "PedalboardDegrade": PedalboardDegrade,
    "PedalboardSpectrogram": PedalboardSpectrogram,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PedalboardDynamics": "Pedalboard Dynamics",
    "PedalboardGuitar": "Pedalboard Guitar",
    "PedalboardFilters": "Pedalboard Filters / EQ",
    "PedalboardEcho": "Pedalboard Echo",
    "PedalboardReverb": "Pedalboard Reverb",
    "PedalboardSpatial": "Pedalboard Spatial (Width + Enhancer)",
    "PedalboardConvolution": "Pedalboard Convolution (IR)",
    "PedalboardPitchTime": "Pedalboard Pitch & Time",
    "PedalboardFadeTrim": "Pedalboard Fade & Trim",
    "PedalboardDegrade": "Pedalboard Degrade",
    "PedalboardSpectrogram": "Pedalboard Spectrogram / Visualizer",
}