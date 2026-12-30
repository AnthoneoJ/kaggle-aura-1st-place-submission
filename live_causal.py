"""Causal K6 and spectral inference with optional persistent window history."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.signal import welch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent / "k6_lib"))
import aura_io as io
import batch_solution as batch
import cov_feats as cov
import cov_ms
import csp_feats as csp
import feats3
import source_weighted as sw

EDGES = (20, 35, 45, 55, 65, 85, 110)


class WindowCache:
    """One recording's chronological history. Create a new cache at session boundaries."""

    def __init__(self, path=None):
        self.path = None if path is None else Path(path).resolve()
        self.records = []

    def _write(self, rows):
        file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False)
        temp = Path(file.name)
        try:
            with file:
                json.dump(rows, file, separators=(",", ":"), allow_nan=False)
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)

    @contextmanager
    def history(self):
        if self.path is None:
            yield self.records, self.records.append
            return

        try:
            with self.path.open(encoding="utf-8") as file:
                rows = json.load(file)
        except FileNotFoundError:
            rows = []
        previous = [
            (np.asarray(row["emg"], dtype=np.float32), np.asarray(row["hand"], dtype=np.float32),
             np.asarray(row["spectrum"], dtype=row["spectrum_dtype"]), row["has_imu"])
            for row in rows
        ]

        def append(window):
            emg, hand, spectrum, has_imu = window
            rows.append(dict(emg=emg.tolist(), hand=hand.tolist(), spectrum=spectrum.tolist(),
                             spectrum_dtype=spectrum.dtype.name, has_imu=has_imu))
            self._write(rows)

        yield previous, append

    def reset(self):
        if self.path is None:
            self.records.clear()
        else:
            self._write([])


def k6_features(emg, hand):
    group = np.zeros(len(emg), dtype=int)
    scaled = cov.scale_tc(emg, group, clip=4.0)
    r = cov.build_both(scaled, group, trace_norm=False).to_numpy("float32")
    m = cov_ms.build(scaled, group).to_numpy("float32")
    bands = []
    for band in csp.BANDS:
        b = csp.file_align(csp.band_signals(scaled, [band])[band], group)
        bands.append(np.einsum("nti,ntj->nij", b, b) / b.shape[1])
    return dict(H=batch.ranknorm(hand, group), R=batch.ranknorm(r, group), M=batch.ranknorm(m, group),
                C=np.stack(bands, axis=1), g=group, batch=group)


def record(raw, imu, hum, timestamps=None, imu_fresh=None):
    emg = io.centre(io.resample_rows(raw.astype(np.float32), 256))
    if imu is None:
        motion = np.zeros((64, 6), dtype=np.float32)
    else:
        selected = imu_fresh if imu_fresh is not None and imu_fresh.sum() >= 6 else slice(None)
        values = imu[selected].astype(np.float32)
        if timestamps is None:
            motion = io.resample_rows(values, 64)
        else:
            t = timestamps[selected].astype(np.float64)
            if t[-1] <= t[0]:
                t = t[0] + np.arange(len(t)) * 1e-3
            grid = np.linspace(t[0], t[-1], 64)
            motion = np.stack([np.interp(grid, t, col) for col in values.T], axis=1).astype(np.float32)
        motion = io.centre(motion)
    hand = feats3.build(emg[None], motion[None]).to_numpy("float32")[0]
    f, psd = welch(hum[:, :8], fs=250, nperseg=min(192, len(hum)), nfft=512, axis=0)
    bands = np.stack([psd[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in zip(EDGES[:-1], EDGES[1:])], axis=1)
    lp = np.log(bands.clip(min=1e-30))
    return emg, hand, lp-lp.mean(axis=1, keepdims=True), imu is not None


class Causal:
    def __init__(self, root):
        self.root = Path(root)
        self.fits = {}
        self.spectral_fit = None

    def predict(self, query, history, use_imu):
        mode = "imu" if use_imu else "emg"
        if mode not in self.fits:
            with np.load(self.root / f"k6_{mode}.npz") as z:
                self.fits[mode] = {key: z[key] for key in z.files}
        params = self.fits[mode]
        history = [r for r in history if r[3]] if use_imu else history
        missing = max(0, 16-len(history))
        e = np.concatenate((params["pool_emg"][:missing], np.stack([r[0] for r in [*history, query]])))
        h = np.concatenate((params["pool_hand"][:missing], np.stack([r[1] for r in [*history, query]])))
        with threadpool_limits(limits=2):
            feat = k6_features(e, h)
            if not use_imu:
                feat["H"] = feat["H"][:, :430]
            x = batch.matrix(feat, params["csp"])[-1:]
            x -= params["mean"]
            x /= params["scale"]
            distance = sw.distance(x, params["train"])
            return np.mean([softmax(4 * (np.exp(-gamma * distance) @ coef), axis=1)[0]
                            for gamma, coef in zip((.5, .5, 1., 1.), params["coef"])], axis=0)

    def spectral(self, query, history):
        if self.spectral_fit is None:
            with np.load(self.root / "spectral.npz") as params:
                self.spectral_fit = dict(params)
        params = self.spectral_fit
        past = [r[2] for r in history[-64:]]
        x = query[2].copy()
        if past:
            x -= len(past)/(len(past)+8) * (np.median(past, axis=0)-params["prior"])
        x = (x.ravel()-params["mean"])/params["scale"]
        return softmax(x @ params["coef"].T + params["bias"])
