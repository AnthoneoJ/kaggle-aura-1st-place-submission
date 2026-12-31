"""Host entry point for the routed Aura classifier."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import xgboost

from aura_live_defs import FuseNet, GEST, dehum_window, make_x, prep_nn, window_stats
from emg_model import Aura, geometric_mean
from live_causal import Causal, WindowCache, record
from model_assets import live_folder, stacker_folder

DEFAULT_CACHE_FILE = ".aura_window_cache.json"
EMG_COLS = [f"ch{i}" for i in range(1, 9)]
IMU_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]


class Router:
    def __init__(self):
        self.root = live_folder()
        self.emg = Aura(self.root)
        self.causal = Causal(self.root)
        self.b1 = None
        self.boosters = {}
        self.whitening = None

    def tree_probabilities(self, window, mode):
        if mode not in self.boosters:
            models = []
            for seed in self.emg.cfg["seeds"]:
                model = xgboost.Booster(params={"device": "cpu", "nthread": 1})
                model.load_model(self.root / f"{mode}_xgb_{seed}.json")
                models.append(model)
            self.boosters[mode] = models
        if self.whitening is None:
            with np.load(self.root / "fold_whitening.npz") as data:
                self.whitening = {k: data[k] for k in data.files}
        x = make_x(window_stats(window), self.whitening)
        if mode == "cache_emg":
            x = x[:, :-12]
        return np.mean([m.inplace_predict(x)[0] for m in self.boosters[mode]], axis=0)

    @torch.inference_mode()
    def b1_probabilities(self, window):
        if self.b1 is None:
            self.b1 = []
            for seed in self.emg.cfg["seeds"]:
                model = FuseNet(tfuse=True)
                model.load_state_dict(torch.load(self.root / f"b1_{seed}.pt", map_location="cpu", weights_only=True))
                self.b1.append(model.eval())
        x = torch.from_numpy(prep_nn(window))
        views = torch.stack([x[:, o:o+256] for o in (0, 16, 32)])
        return geometric_mean([model(views[:, :8], views[:, 8:]).softmax(1).mean(0).numpy()
                               for model in self.b1])

    def predict_proba(self, window, imu=None, cache=None, allow_imu=True):
        if cache is not None and not isinstance(cache, WindowCache):
            raise TypeError("cache must be a WindowCache or None")
        timestamps, imu_fresh = None, None
        if hasattr(window, "columns"):
            if imu is None and allow_imu and all(c in window.columns for c in IMU_COLS):
                imu = window[IMU_COLS].to_numpy()
            if "t" in window.columns:
                t = window["t"].to_numpy(dtype=float)
                if np.isfinite(t).all() and (np.diff(t) >= 0).all():
                    timestamps = t
            if "imu_new" in window.columns:
                imu_fresh = np.asarray(window["imu_new"]) == 1
            source = window[[*EMG_COLS, *(["emg_new"] if "emg_new" in window.columns else [])]]
            raw = source[EMG_COLS].to_numpy()
        else:
            raw = np.asarray(window)
            if raw.ndim == 2 and raw.shape[1] == 14:
                imu = raw[:, 8:] if imu is None else imu
                raw = raw[:, :8]
            source = raw
        if not allow_imu:
            imu = None
        if imu is not None:
            imu = np.asarray(imu, dtype=np.float32).astype(np.float64)
            if imu.shape != (len(raw), 6) or not np.isfinite(imu).all() or not np.any(imu):
                imu = None
        base, f, rms_xgb, nmf = self.emg.predict_proba(source, parts=True)
        if imu is None and cache is None:
            return base
        raw = np.asarray(raw, dtype=np.float32).astype(np.float64)
        motion = np.zeros((len(raw), 6)) if imu is None else imu
        complete = np.column_stack((raw, motion))
        hum = dehum_window(complete - complete.mean(axis=0))
        if imu is not None:
            network = .75*self.b1_probabilities(hum) + .25*nmf
            tree = .5*self.tree_probabilities(hum, "imu") + .5*rms_xgb
        else:
            network = f
            tree = self.tree_probabilities(hum, "cache_emg")
        if cache is None:
            return (network + tree) / 2
        query = record(raw, imu, hum, timestamps, imu_fresh)
        with cache.history() as (previous, append):
            k6 = self.causal.predict(query, previous, imu is not None)
            combined = (network + tree + k6) / 3
            if imu is None:
                combined = .85*combined + .15*self.causal.spectral(query, previous)
            append(query)
        return combined


@lru_cache(maxsize=1)
def _router():
    return Router()


def predict(window=None, folder=None, *, imu=None, cache=True, allow_imu=True):
    """Return one live gesture or a mapping of CSV names to leaderboard gestures."""
    if folder is not None:
        from emg_model import predict as alternate

        directory = Path(folder)
        if window is not None and ((directory / "stacker.npz").is_file()
                                   or (directory / "config.json").is_file()):
            return alternate(window, folder=directory)
        from leaderboard_stack import LeaderboardStack

        return LeaderboardStack(stacker_folder()).predict_folder(directory)
    if cache is True:
        cache = WindowCache(DEFAULT_CACHE_FILE)
    elif cache is False:
        cache = None
    probabilities = _router().predict_proba(window, imu=imu, cache=cache, allow_imu=allow_imu)
    return GEST[int(np.argmax(probabilities))]
