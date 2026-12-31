"""Discover optional recordings and live arrays in attached Kaggle datasets."""
from pathlib import Path

import numpy as np
import pandas as pd

from leaderboard_inference import CHANNELS, REQUIRED, read_recordings
from predict_window import WindowCache, predict


def discover_inputs(inputs, models):
    inputs = Path(inputs).resolve()
    models = Path(models).resolve()
    csv_folders, arrays = set(), []
    for path in sorted(inputs.rglob("*")):
        if not path.is_file() or path.is_relative_to(models):
            continue
        relative = path.relative_to(inputs)
        if relative.parts[0] in ("competitions", "notebooks") or "competition_data" in relative.parts:
            continue
        if path.name.lower().endswith((".csv", ".csv.gz")):
            try:
                columns = pd.read_csv(path, nrows=0).columns
            except (pd.errors.EmptyDataError, UnicodeDecodeError):
                continue
            if set(REQUIRED).issubset(columns):
                csv_folders.add(path.parent)
        elif path.suffix.lower() == ".npy":
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            if data.ndim in (2, 3) and data.shape[-1] in (8, 14):
                arrays.append(path)
    return sorted(csv_folders), arrays


def _live_options(count, imu, cache):
    if count > 1 and (imu is not None or isinstance(cache, WindowCache)):
        raise ValueError("Pass a single recording when supplying an IMU array or a WindowCache.")
    if not (cache is True or cache is False or cache is None or isinstance(cache, WindowCache)):
        raise TypeError("cache must be True, False, None or a WindowCache")
    return np.asarray(imu) if imu is not None else None


def _window_imu(imu, index, count):
    if imu is None:
        return None
    if imu.ndim == 2 and count == 1:
        return imu
    if imu.ndim == 3 and len(imu) == count:
        return imu[index]
    raise ValueError("Supply one IMU array per window, in capture order.")


def live_recordings(source, *, imu=None, cache=True, allow_imu=True):
    """Score recordings with a separate history per file by default."""
    recordings = read_recordings(source)
    imu = _live_options(len(recordings), imu, cache)
    rows = []
    for recording in recordings:
        history = WindowCache() if cache is True else cache
        windows = recording.groupby("action_id", sort=False)
        for index, (action, window) in enumerate(windows):
            window = window.copy()
            emg = CHANNELS[:8]
            window[emg] = window[emg] - window[emg].mean()
            motion = _window_imu(imu, index, len(windows))
            rows.append((action, predict(window, imu=motion, cache=history, allow_imu=allow_imu)))
    return pd.DataFrame(rows, columns=["action_id", "gesture"])


def live_arrays(paths, *, imu=None, cache=True, allow_imu=True):
    """Score NumPy windows in file order with the live predictor options."""
    paths = list(paths)
    imu = _live_options(len(paths), imu, cache)
    rows = []
    for path in paths:
        data = np.load(path, allow_pickle=False)
        windows = data[None] if data.ndim == 2 else data
        history = WindowCache() if cache is True else cache
        for index, window in enumerate(windows):
            values = np.array(window, dtype=np.float64, copy=True)
            values[:, :8] -= values[:, :8].mean(axis=0)
            motion = _window_imu(imu, index, len(windows))
            rows.append((str(path), index, predict(values, imu=motion, cache=history, allow_imu=allow_imu)))
    return pd.DataFrame(rows, columns=["file", "window", "gesture"])
