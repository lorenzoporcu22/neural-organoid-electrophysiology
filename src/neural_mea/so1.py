"""Utilities for the SO1 recordings of DANDI:001336 (Acha et al., shell MEAs).

Units
-----
The ``ES`` ElectricalSeries is declared in volts with conversion = 1.0, but the
values are millivolts: every sample is an exact multiple of 0.000195 (the
0.195 uV step of the Intan RHS ADC) and the largest values sit at +/-6.389, the
ADC full scale in mV. Background noise in the 300-3000 Hz band is about 2 uV
once the values are read as mV. All functions here return microvolts;
``read_so1_recording`` applies the same correction to a SpikeInterface recording.
``ES_STIM`` (BO2/BO14) holds the stimulation current in mA, not a voltage.

Stimulation
-----------
Every SO1 stimulation is a train of 10 pulses at 5 Hz (0.2 s apart, 1.8 s in
total). The train is not always in the file labelled PostStim: on some days it
sits inside the PreStim file, and on 230622 it is only in the Full file
(Full = PreStim + 4 s containing the train + PostStim). Trains are therefore
located from the signal, not from file names or metadata.
"""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

MV_TO_UV = 1000.0
ADC_STEP_MV = 0.000195
RAIL_UV = 6380.0          # samples at or above this |value| are treated as saturated
CHANNEL_NAMES = {1: "West", 2: "East", 3: "North"}   # electrode table order


# --------------------------------------------------------------------------- I/O

def list_so1_files(raw_dir: str | Path) -> pd.DataFrame:
    """Return one row per SO1 NWB file with date, kind, duration and sampling rate."""
    rows = []
    for path in sorted(Path(raw_dir).glob("*.nwb")):
        m = re.search(r"ses-SO1-(\d{6})-(\w+?)_ecephys", path.name)
        if m is None:
            continue
        with h5py.File(path, "r") as h:
            n, n_ch = h["acquisition/ES/data"].shape
            fs = float(h["acquisition/ES/starting_time"].attrs["rate"])
        rows.append({"date": m.group(1), "kind": m.group(2), "path": path,
                     "file": path.name, "n_channels": n_ch, "fs": fs,
                     "duration_s": n / fs})
    return pd.DataFrame(rows)


def read_uv(path: str | Path, start_s: float, stop_s: float) -> tuple[np.ndarray, float]:
    """Read ES between two times (s) and return (samples x channels in uV, fs)."""
    with h5py.File(path, "r") as h:
        ds = h["acquisition/ES/data"]
        fs = float(h["acquisition/ES/starting_time"].attrs["rate"])
        a = max(0, int(round(start_s * fs)))
        b = min(ds.shape[0], int(round(stop_s * fs)))
        x = np.asarray(ds[a:b, :], dtype=np.float64) * MV_TO_UV
    return x, fs


def check_units(path: str | Path, n_samples: int = 1_000_000) -> dict:
    """Quantization check: if values are mV, the smallest step is 0.000195."""
    with h5py.File(path, "r") as h:
        ds = h["acquisition/ES/data"]
        x = np.asarray(ds[: min(n_samples, ds.shape[0]), 0])
        unit = ds.attrs.get("unit")
        unit = unit.decode() if isinstance(unit, bytes) else unit
    steps = np.diff(np.unique(x))
    on_grid = np.mean(np.abs(x / ADC_STEP_MV - np.round(x / ADC_STEP_MV)) < 1e-3)
    return {"declared_unit": unit, "min_step": float(steps.min()),
            "fraction_on_0.000195_grid": float(on_grid)}


# ----------------------------------------------------------- stimulation pulses

def detect_pulses(path: str | Path, slope_uv: float = 300.0, chunk_s: float = 60.0,
                  merge_s: float = 0.05) -> np.ndarray:
    """Times (s) of steep transients: |x[t] - x[t-1]| > slope_uv on any channel.

    Neural spikes change by a few uV per sample at 30 kHz; stimulation pulses
    and switching transients change by hundreds of uV to mV.
    """
    with h5py.File(path, "r") as h:
        ds = h["acquisition/ES/data"]
        fs = float(h["acquisition/ES/starting_time"].attrs["rate"])
        n = ds.shape[0]
        step = int(chunk_s * fs)
        hits = []
        for c0 in range(0, n, step):
            a = max(0, c0 - 1)
            x = np.asarray(ds[a:c0 + step, :], dtype=np.float64) * MV_TO_UV
            d = np.abs(np.diff(x, axis=0)).max(axis=1)
            hits.append(np.flatnonzero(d > slope_uv) + a + 1)
    idx = np.concatenate(hits) if hits else np.array([], dtype=int)
    if idx.size == 0:
        return np.array([])
    t = idx / fs
    starts = np.r_[0, np.flatnonzero(np.diff(t) > merge_s) + 1]
    return t[starts]


def group_trains(pulses: np.ndarray, max_gap_s: float = 1.0,
                 min_pulses: int = 5) -> tuple[pd.DataFrame, np.ndarray]:
    """Split pulse times into trains (>= min_pulses, gaps <= max_gap_s) and isolated transients."""
    trains, isolated = [], []
    if pulses.size:
        breaks = np.r_[0, np.flatnonzero(np.diff(pulses) > max_gap_s) + 1, pulses.size]
        for a, b in zip(breaks[:-1], breaks[1:]):
            p = pulses[a:b]
            if p.size >= min_pulses:
                trains.append({"onset_s": p[0], "last_pulse_s": p[-1], "n_pulses": p.size,
                               "median_ipi_s": float(np.median(np.diff(p)))})
            else:
                isolated.extend(p.tolist())
    return pd.DataFrame(trains), np.asarray(isolated)


# ------------------------------------------------------------------ block QC

def bandpass(x: np.ndarray, fs: float, lo: float = 300.0, hi: float = 3000.0,
             order: int = 3) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def mad_sd(x: np.ndarray, axis: int = 0) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


def block_features(path: str | Path, block_s: float = 1.0, chunk_s: float = 60.0,
                   pad_s: float = 1.0) -> pd.DataFrame:
    """Per-channel features in consecutive blocks.

    n_sat     samples at the ADC rail
    hf_sd     robust SD of the 300-3000 Hz signal (uV), i.e. the noise floor
    hf_peak   largest |300-3000 Hz| value (uV)
    lf_range  peak-to-peak of 10 ms means (uV): slow deflections, settling, drift
    """
    rows = []
    with h5py.File(path, "r") as h:
        ds = h["acquisition/ES/data"]
        fs = float(h["acquisition/ES/starting_time"].attrs["rate"])
        n, n_ch = ds.shape
        B, C, P = int(block_s * fs), int(chunk_s * fs), int(pad_s * fs)
        m = int(0.01 * fs)
        for c0 in range(0, n, C):
            c1 = min(n, c0 + C)
            a, b = max(0, c0 - P), min(n, c1 + P)
            x = np.asarray(ds[a:b, :], dtype=np.float64) * MV_TO_UV
            hf = bandpass(x, fs)[c0 - a:c1 - a]
            xr = x[c0 - a:c1 - a]
            for s in range(0, c1 - c0, B):
                e = min(c1 - c0, s + B)
                if e - s < B // 2:
                    continue
                blk, hb = xr[s:e], hf[s:e]
                means = blk[: (e - s) // m * m].reshape(-1, m, n_ch).mean(axis=1)
                sd = mad_sd(hb)
                for ch in range(n_ch):
                    rows.append({"start_s": (c0 + s) / fs, "end_s": (c0 + e) / fs,
                                 "channel": ch + 1,
                                 "n_sat": int((np.abs(blk[:, ch]) >= RAIL_UV).sum()),
                                 "hf_sd": float(sd[ch]),
                                 "hf_peak": float(np.abs(hb[:, ch]).max()),
                                 "lf_range": float(np.ptp(means[:, ch]))})
    return pd.DataFrame(rows)


def merge_intervals(intervals: list[tuple[float, float]], gap: float = 0.0) -> list[tuple[float, float]]:
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ------------------------------------------------------ SpikeInterface helpers

def read_so1_recording(path: str | Path):
    """Open ES with SpikeInterface, correct its gain and return a float recording in uV.

    ``read_nwb_recording`` takes the NWB declaration at face value (volts,
    conversion 1.0) and sets a gain of 1e6 to uV. The values are mV, so the gain
    is set to 1000 before scaling.
    """
    import spikeinterface.extractors as se
    import spikeinterface.preprocessing as spre

    rec = se.read_nwb_recording(path, electrical_series_path="acquisition/ES")
    rec.set_channel_gains(MV_TO_UV)
    rec.set_channel_offsets(0.0)
    return spre.scale_to_uV(rec)


def merge_close_peaks(peaks: np.ndarray, fs: float, dead_ms: float = 1.0) -> np.ndarray:
    """Keep one peak per spike when detecting both polarities.

    SpikeInterface's ``by_channel`` detector looks for positive and negative
    peaks separately, so the trough and the rebound of one spike can both be
    detected. On each channel, peaks closer than ``dead_ms`` are merged and the
    one with the largest absolute amplitude is kept.
    """
    dead = int(dead_ms * 1e-3 * fs)
    kept = []
    for ch in np.unique(peaks["channel_index"]):
        p = np.sort(peaks[peaks["channel_index"] == ch], order="sample_index")
        out = []
        for pk in p:
            if out and pk["sample_index"] - out[-1]["sample_index"] < dead:
                if abs(pk["amplitude"]) > abs(out[-1]["amplitude"]):
                    out[-1] = pk
            else:
                out.append(pk)
        kept.extend(out)
    kept = np.array(kept, dtype=peaks.dtype)
    return np.sort(kept, order="sample_index") if kept.size else kept


def in_intervals(t: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    """Boolean mask of the times that fall inside any [start, end) interval."""
    bad = np.zeros(t.shape, dtype=bool)
    for a, b in intervals:
        bad |= (t >= a) & (t < b)
    return bad
