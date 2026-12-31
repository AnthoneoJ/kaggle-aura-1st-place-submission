"""Offline single-window inference for the Aura eight-channel submission."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch
import xgboost
from model_assets import live_folder
from scipy import signal

from aura_live_defs import GEST, RingNet, GestureModel, AMP_BAND, dehum_window, prep_nn, window_stats, make_x


def rms_trace(emg):
    grid = np.linspace(0, 1, 280, endpoint=False)
    sample = np.arange(len(emg)) / len(emg)
    wave = np.stack([np.interp(grid, sample, c) for c in emg[:, :8].T], axis=1)
    wave = signal.sosfiltfilt(AMP_BAND, wave - wave.mean(axis=0), axis=0)
    return np.sqrt((wave.reshape(28, 10, 8)**2).mean(axis=1)).astype(np.float32)


def summary(trace):
    return np.concatenate((trace.mean(axis=0), trace.max(axis=0),
                           trace[-7:].mean(axis=0) - trace[:7].mean(axis=0),
                           trace.argmax(axis=0) / (len(trace) - 1))).astype(np.float32)


def proportions(model, frames):
    x = frames.reshape(-1, 8)
    activation = model.transform(x) * np.linalg.norm(model.components_, axis=1)
    total = activation.sum(axis=1, keepdims=True)
    return np.divide(activation, total, out=np.zeros_like(activation), where=total > 0).reshape(*frames.shape[:-1], 4)


def geometric_mean(probabilities):
    p = np.exp(np.log(np.clip(probabilities, 1e-7, 1.0)).mean(axis=0))
    return p / p.sum(axis=-1, keepdims=True)


class Aura:
    def __init__(self, directory=None):
        root = Path(directory) if directory else live_folder()
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.cfg = cfg
        torch.set_num_threads(1)
        self.f = []
        self.gesture = []
        self.xgb = []
        for seed in cfg["seeds"]:
            net = RingNet("inv", cfg["width"], cfg["drop"])
            net.load_state_dict(torch.load(root / f"f_{seed}.pt", map_location="cpu", weights_only=True))
            self.f.append(net.eval())
            net = GestureModel(4, False)
            net.load_state_dict(torch.load(root / f"gesture_{seed}.pt", map_location="cpu", weights_only=True))
            self.gesture.append(net.eval())
            booster = xgboost.Booster(params={"nthread": 1, "device": "cpu"})
            booster.load_model(root / f"xgb_{seed}.json")
            self.xgb.append(booster)
        with np.load(root / "whitening.npz") as data:
            self.isq = {name: data[name] for name in data.files}
        self.nmf = joblib.load(root / "nmf.joblib")

    @torch.inference_mode()
    def predict_proba(self, window, *, parts=False):
        fresh = None
        if hasattr(window, "columns"):
            if "emg_new" in window.columns:
                fresh = np.asarray(window["emg_new"]).astype(bool)
            window = window[[f"ch{i}" for i in range(1, 9)]]
        w = np.asarray(window, dtype=np.float32).astype(np.float64)
        if w.ndim != 2 or w.shape[1] != 8 or len(w) < 50 or not np.isfinite(w).all():
            raise ValueError("Expected at least 50 finite rows with eight EMG channels")
        observed = w if fresh is None else w[fresh]
        if len(observed) < 2:
            observed = np.zeros((2, 8))
        w = w - w.mean(axis=0)
        hum = dehum_window(np.column_stack((w, np.zeros((len(w), 6)))))
        tensor = torch.from_numpy(prep_nn(hum))
        views = torch.stack([tensor[:, o:o+256] for o in (0, 16, 32)])
        probs_f = geometric_mean([net(views[:, :8], views[:, 8:]).softmax(1).mean(0).numpy()
                                  for net in self.f])

        x = np.column_stack((make_x(window_stats(hum), self.isq)[:, :-12],
                             summary(rms_trace(hum) / self.cfg["xgb_scale"])[None, :]))
        probs_xgb = np.mean([model.inplace_predict(x)[0] for model in self.xgb], axis=0)

        trace = rms_trace(observed) / self.cfg["nmf_scale"]
        nmf_input = torch.from_numpy(proportions(self.nmf, trace)).T.unsqueeze(0)
        probs_nmf = geometric_mean([net(nmf_input).softmax(1)[0].numpy() for net in self.gesture])
        blend = .375 * probs_f + .5 * probs_xgb + .125 * probs_nmf
        return (blend, probs_f, probs_xgb, probs_nmf) if parts else blend

    def predict(self, window):
        return GEST[int(self.predict_proba(window).argmax())]


@lru_cache(maxsize=2)
def _model(folder):
    if folder is None:
        return Aura()
    root = Path(folder)
    if (root / "stacker.npz").is_file():
        from leaderboard_stack import LeaderboardStack
        return LeaderboardStack(root)
    return Aura(root)


def predict(window, folder=None):
    """Predict one gesture using the default live model or an explicit model folder.

    The default accepts an N by 8 EMG window in ch1 through ch8 order. A leaderboard
    stacker folder accepts four six-class member probability vectors instead.
    """
    return _model(None if folder is None else str(Path(folder).resolve())).predict(window)
