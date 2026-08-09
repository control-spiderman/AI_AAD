"""ECG figures for the public research demo."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MultipleLocator

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PAPER_LAYOUT = [
    (0, 0, 0, 0, 250),
    (3, 0, 1, 250, 500),
    (6, 0, 2, 500, 750),
    (9, 0, 3, 750, 1000),
    (1, 1, 0, 0, 250),
    (4, 1, 1, 250, 500),
    (7, 1, 2, 500, 750),
    (10, 1, 3, 750, 1000),
    (2, 2, 0, 0, 250),
    (5, 2, 1, 250, 500),
    (8, 2, 2, 500, 750),
    (11, 2, 3, 750, 1000),
]
ATTENTION_CMAP = LinearSegmentedColormap.from_list(
    "taad_attention",
    ["#243A5A", "#187C7A", "#F0C541", "#C72C41"],
)


def _layout(signal: np.ndarray) -> tuple[float, dict[int, float], float]:
    peak_to_peak = []
    for lead_index, _, _, start, end in PAPER_LAYOUT:
        segment = signal[lead_index, start:end]
        width = float(np.ptp(segment))
        if width > 0:
            peak_to_peak.append(width)
    rhythm_width = float(np.ptp(signal[1]))
    if rhythm_width > 0:
        peak_to_peak.append(rhythm_width)
    global_width = np.percentile(peak_to_peak, 95) if peak_to_peak else 1.0
    half_amplitude = max(global_width * 0.55, 0.3)
    row_spacing = max(half_amplitude * 2.8, 1.8)
    return (
        half_amplitude,
        {0: 2 * row_spacing, 1: row_spacing, 2: 0.0},
        -(row_spacing * 1.35),
    )


def _prepare_axis(signal: np.ndarray, height: float):
    half_amplitude, row_y, rhythm_y = _layout(signal)
    figure, axis = plt.subplots(figsize=(14, height), dpi=120)
    figure.patch.set_facecolor("#FFFFFF")
    axis.set_facecolor("#FFFFFF")
    axis.set_xlim(-0.2, 10.25)
    axis.set_ylim(
        rhythm_y - half_amplitude - 0.5,
        row_y[0] + half_amplitude + 0.65,
    )
    axis.xaxis.set_major_locator(MultipleLocator(0.2))
    axis.xaxis.set_minor_locator(MultipleLocator(0.04))
    axis.yaxis.set_major_locator(MultipleLocator(0.5))
    axis.yaxis.set_minor_locator(MultipleLocator(0.1))
    axis.grid(which="major", color="#E9C7C7", linewidth=0.35, zorder=0)
    axis.grid(which="minor", color="#F5E5E5", linewidth=0.12, zorder=0)
    axis.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return figure, axis, half_amplitude, row_y, rhythm_y


def _metadata_line(metadata: dict) -> str:
    parts = []
    if metadata.get("age") is not None:
        parts.append(f"Age {metadata['age']}")
    if metadata.get("gender"):
        parts.append("Male" if metadata["gender"] == "男" else "Female")
    if metadata.get("heart_rate") is not None:
        parts.append(f"HR {metadata['heart_rate']} bpm")
    if metadata.get("QRS_ms") is not None:
        parts.append(f"QRS {metadata['QRS_ms']} ms")
    if metadata.get("QTc_ms") is not None:
        parts.append(f"QTc {metadata['QTc_ms']} ms")
    return " | ".join(parts)


def plot_ecg(signal: np.ndarray, metadata: dict | None = None, fs: int = 100):
    signal = np.asarray(signal, dtype=float)
    figure, axis, half_amplitude, row_y, rhythm_y = _prepare_axis(signal, 7.6)
    for lead_index, row, column, start, end in PAPER_LAYOUT:
        segment = signal[lead_index, start:end]
        time = np.arange(segment.size) / fs + column * 2.5
        axis.plot(time, segment + row_y[row], color="#171717", linewidth=0.75, zorder=2)
        axis.text(
            column * 2.5 + 0.04,
            row_y[row] + half_amplitude * 0.82,
            LEAD_NAMES[lead_index],
            fontsize=9,
            fontweight="bold",
            color="#243A5A",
        )
    time = np.arange(1000) / fs
    axis.plot(time, signal[1] + rhythm_y, color="#171717", linewidth=0.75, zorder=2)
    axis.text(0.04, rhythm_y + half_amplitude * 0.82, "II rhythm", fontsize=9, fontweight="bold", color="#243A5A")
    if metadata:
        axis.text(0, row_y[0] + half_amplitude + 0.42, _metadata_line(metadata), fontsize=9, color="#404040")
    figure.tight_layout(pad=0.5)
    return figure


def _colored_trace(axis, time, values, attention, offset, norm):
    points = np.column_stack([time, values + offset]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    collection = LineCollection(
        segments,
        cmap=ATTENTION_CMAP,
        norm=norm,
        linewidths=1.0,
        capstyle="round",
    )
    collection.set_array(attention[:-1])
    axis.add_collection(collection)


def plot_attention(
    signal: np.ndarray,
    attention: np.ndarray,
    metadata: dict | None = None,
    fs: int = 100,
):
    signal = np.asarray(signal, dtype=float)
    attention = np.asarray(attention, dtype=float)
    figure, axis, half_amplitude, row_y, rhythm_y = _prepare_axis(signal, 8.1)
    norm = Normalize(vmin=0.0, vmax=1.0)
    for lead_index, row, column, start, end in PAPER_LAYOUT:
        segment = signal[lead_index, start:end]
        time = np.arange(segment.size) / fs + column * 2.5
        # All short leads occupy the first 2.5 seconds in the model tensor.
        _colored_trace(axis, time, segment, attention[:250], row_y[row], norm)
        axis.text(
            column * 2.5 + 0.04,
            row_y[row] + half_amplitude * 0.82,
            LEAD_NAMES[lead_index],
            fontsize=9,
            fontweight="bold",
            color="#243A5A",
        )
    time = np.arange(1000) / fs
    _colored_trace(axis, time, signal[1], attention, rhythm_y, norm)
    axis.text(0.04, rhythm_y + half_amplitude * 0.82, "II rhythm", fontsize=9, fontweight="bold", color="#243A5A")
    if metadata:
        axis.text(0, row_y[0] + half_amplitude + 0.42, _metadata_line(metadata), fontsize=9, color="#404040")
    scalar = plt.cm.ScalarMappable(cmap=ATTENTION_CMAP, norm=norm)
    scalar.set_array([])
    colorbar_axis = figure.add_axes([0.935, 0.18, 0.012, 0.50])
    colorbar = figure.colorbar(scalar, cax=colorbar_axis)
    colorbar.set_ticks([0, 0.5, 1])
    colorbar.set_ticklabels(["Lower", "", "Higher"])
    colorbar.ax.tick_params(labelsize=7)
    colorbar.ax.set_ylabel("Last-layer cross-attention", rotation=270, labelpad=15, fontsize=8)
    colorbar.outline.set_visible(False)
    figure.subplots_adjust(left=0.02, right=0.91, top=0.95, bottom=0.03)
    return figure

