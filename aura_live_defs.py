import os, json, glob
import numpy as np
from scipy import signal

GEST = ['rest', 'fist', 'open', 'point', 'pinch', 'thumb-up']
EPS = 1e-9
L_STORE, L_IN, TTA_OFFS = 288, 256, (0, 16, 32)
BP = signal.butter(4, [0.08, 0.44], btype='bandpass', fs=1.0, output='sos')
BP1 = signal.butter(4, [0.08, 0.20], btype='bandpass', fs=1.0, output='sos')
BP2 = signal.butter(4, [0.20, 0.44], btype='bandpass', fs=1.0, output='sos')
IU0, IU1 = np.triu_indices(8, 1)
TS_IU = np.triu_indices(8)
TS_W = np.where(TS_IU[0] == TS_IU[1], 1.0, np.sqrt(2.0))


def adaptive_notch(x):
    f, p = signal.welch(x, fs=1.0, nperseg=min(len(x), 128), axis=0)
    P = p.sum(1)
    m = (f > 0.12) & (f < 0.32)
    if m.sum() < 3:
        return x
    k = np.argmax(P[m]); f0 = f[m][k]
    if P[m][k] / (np.median(P[m]) + EPS) < 6:
        return x
    sos = signal.tf2sos(*signal.iirnotch(f0, 20.0, fs=1.0))
    return signal.sosfiltfilt(sos, x, axis=0)


def dehum(x):
    """Window-local mains-hum removal: sinusoids (and 2nd harmonics) at the strongest peak near 0.200 and near 0.240
    cycles/row, both always fitted on this window only (so it never decides between 50 and 60 Hz).
    Identical to the training notebooks (`AURA_HUM=1`); from the Apache-2.0 aura-emg hum-removal notebook (arsen123)."""
    FAMILIES = [np.arange(.194, .2061, .0004), np.arange(.234, .2461, .0004)]
    x = np.asarray(x, dtype=np.float64); T = len(x)
    if T < 32:
        return x
    xc = x - x.mean(0); n = np.arange(T); freqs = []
    for grid in FAMILIES:
        E = np.exp(-2j * np.pi * np.outer(grid, n))
        f0 = grid[np.argmax((np.abs(E @ xc) ** 2).sum(1))]
        freqs += [h * f0 for h in (1, 2) if h * f0 < .5]
    cols = []
    for f in freqs:
        cols.extend([np.cos(2 * np.pi * f * n), np.sin(2 * np.pi * f * n)])
    A = np.c_[np.ones(T), np.stack(cols, 1)]
    coef = np.linalg.lstsq(A, x, rcond=None)[0]
    return x - A[:, 1:] @ coef[1:]


def dehum_window(w):
    """Mean-centred (n, 14) window -> same window with hum removed from the 8 EMG channels (IMU unchanged)."""
    e = dehum(w[:, :8]); e = e - e.mean(0, keepdims=True)
    return np.hstack([e, w[:, 8:]])


def fix_len(X):
    n = len(X)
    if n >= L_STORE:
        a = (n - L_STORE) // 2
        return X[a:a + L_STORE]
    p = L_STORE - n
    while p > 0:
        q = min(p, len(X) - 1)
        X = np.pad(X, ((q // 2, q - q // 2), (0, 0)), mode='symmetric'); p -= q
    return X


def prep_nn(w):
    xf = signal.sosfiltfilt(BP, adaptive_notch(signal.detrend(w[:, :8], axis=0)), axis=0)
    return fix_len(np.hstack([xf, w[:, 8:]])).T.astype(np.float32)


def normcov(x):
    c = x.T @ x / len(x)
    return c / (np.trace(c) + EPS) + 1e-6 * np.eye(8)


def window_stats(w):
    """Per-window statistics for the XGBoost features (v4 `feats`)."""
    n = len(w)
    emg, imu = w[:, :8], w[:, 8:]
    xn = adaptive_notch(signal.detrend(emg, axis=0))
    xf = signal.sosfiltfilt(BP, xn, axis=0)
    rms = np.sqrt((xf ** 2).mean(0)) + EPS
    mav = np.abs(xf).mean(0) + EPS
    d1 = np.diff(xf, axis=0); d2 = np.diff(d1, axis=0)
    wl = np.abs(d1).sum(0) / n + EPS
    zc = (np.diff(np.signbit(xf).astype(int), axis=0) != 0).mean(0)
    ssc = ((d1[1:] * d1[:-1]) < 0).mean(0)
    v0, v1, v2 = xf.var(0) + EPS, d1.var(0) + EPS, d2.var(0) + EPS
    mob = np.sqrt(v1 / v0); cmp_ = np.sqrt(v2 / v1) / mob
    cov = normcov(xf)
    cov1 = normcov(signal.sosfiltfilt(BP1, xn, axis=0))
    cov2 = normcov(signal.sosfiltfilt(BP2, xn, axis=0))
    E = np.r_[np.log(imu.std(0) + 1e-3), np.log(np.ptp(imu, axis=0) + 1e-3)]
    f32 = lambda a: np.asarray(a, np.float32)
    return dict(zc=f32(zc), ssc=f32(ssc), mob=f32(mob), cmp=f32(cmp_), lr=f32(np.log(rms)), lm=f32(np.log(mav)),
                lw=f32(np.log(wl)), cov=f32(cov), cov1=f32(cov1), cov2=f32(cov2), E=f32(E))


def _sym_fun(C, fn):
    w, v = np.linalg.eigh(C)
    return (v * fn(w)[..., None, :]) @ np.swapaxes(v, -1, -2)


def ts_transform(cov, isq):
    S = _sym_fun(isq @ cov.astype(np.float64) @ isq, np.log)
    return (S[TS_IU[0], TS_IU[1]] * TS_W).astype(np.float32)


def corr_of(cov):
    dg = np.sqrt(np.diag(cov))
    return cov / (dg[:, None] * dg[None, :])


def make_x(d, isq):
    """Feature vector (SLCTME groups) of one window; same column order as the training matrix."""
    lr, lm, lw = d['lr'], d['lm'], d['lw']
    parts = [np.r_[d['zc'], d['ssc'], d['mob'], d['cmp'], lr - lr.mean(), lm - lm.mean(), lw - lw.mean()],
             np.r_[lr, lm, lw], corr_of(d['cov'])[IU0, IU1], ts_transform(d['cov'], isq['cov']),
             ts_transform(d['cov1'], isq['cov1']), ts_transform(d['cov2'], isq['cov2']), d['E']]
    return np.concatenate(parts).astype(np.float32)[None]



import torch
from torch import nn
from torch.nn import functional as F
CLIP=10.0
AMP_BAND=signal.butter(4, (5,45), btype='bandpass', fs=200, output='sos')
GESTURES=GEST
FINGERS=('thumb','index','middle','ring','pinky')

class RingConv(nn.Module):
    def __init__(self, cin, cout, kh, kw, sw=1, dh=1):
        super().__init__()
        self.ph, self.pw = dh * (kh - 1) // 2, (kw - 1) // 2
        self.conv = nn.Conv2d(cin, cout, (kh, kw), stride=(1, sw), dilation=(dh, 1), bias=False)
    def forward(self, x):
        x = F.pad(x, (self.pw, self.pw, 0, 0))
        if self.ph:
            x = torch.cat([x[:, :, -self.ph:], x, x[:, :, :self.ph]], 2)
        return self.conv(x)

def cbr2(cin, cout, k, s=(1, 1), p=(0, 0)):
    return [nn.Conv2d(cin, cout, k, stride=s, padding=p, bias=False), nn.BatchNorm2d(cout), nn.GELU()]

def cbr1(cin, cout, k, s=1):
    return [nn.Conv1d(cin, cout, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.GELU()]

class RingNet(nn.Module):
    def __init__(self, head='inv', width=48, drop=0.3, emg_scale=1.0, imu_scale=np.ones(6), aux=0):
        super().__init__()
        self.head = head
        self.register_buffer('emg_scale', torch.tensor(float(emg_scale)))
        self.register_buffer('imu_scale', torch.tensor(np.asarray(imu_scale, np.float32)).view(1, 6, 1))
        W = width
        self.temporal = nn.Sequential(*cbr2(1, 16, (1, 7), p=(0, 3)), *cbr2(16, 32, (1, 7), (1, 2), (0, 3)),
                                      *cbr2(32, 32, (1, 5), (1, 2), (0, 2)))
        self.ring = nn.Sequential(RingConv(32, W, 3, 5, sw=2), nn.BatchNorm2d(W), nn.GELU(),
                                  RingConv(W, W, 3, 3), nn.BatchNorm2d(W), nn.GELU(),
                                  RingConv(W, W, 3, 3, dh=2), nn.BatchNorm2d(W), nn.GELU())
        self.imu = nn.Sequential(*cbr1(6, 16, 7), *cbr1(16, 32, 5, 2), *cbr1(32, 32, 5, 2))
        d = (4 * W if head == 'inv' else 2 * W * 8) + 64
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 6))
        self.aux = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, aux)) if aux else None
    def forward(self, emg, imu, aux=False):
        e = CLIP * torch.tanh(emg / (self.emg_scale * CLIP))
        i = CLIP * torch.tanh(imu / (self.imu_scale * CLIP))
        x = self.ring(self.temporal(e.unsqueeze(1)))
        f = torch.cat([x.mean(3), x.amax(3)], 1)
        h = torch.cat([f.mean(2), f.amax(2)], 1) if self.head == 'inv' else f.flatten(1)
        z = self.imu(i)
        z = torch.cat([z.mean(2), z.amax(2)], 1)
        ft = torch.cat([h, z], 1)
        return (self.cls(ft), self.aux(ft)) if aux else self.cls(ft)


class TemporalEncoder(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            nn.Conv1d(channels, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.GELU(),
        )


class ForceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TemporalEncoder(8)
        self.force = nn.Conv1d(32, len(FINGERS), 1)

    def forward(self, x):
        return self.force(self.encoder(x)).transpose(1, 2)


class GestureModel(nn.Module):
    def __init__(self, channels, use_force):
        super().__init__()
        self.stage1 = ForceModel() if use_force else None
        self.temporal = TemporalEncoder(32 + len(FINGERS) if use_force else channels)
        self.classifier = nn.Linear(64, len(GESTURES))

    def forward(self, x):
        if self.stage1 is not None:
            latent = self.stage1.encoder(x)
            x = torch.cat((latent, self.stage1.force(latent)), dim=1)
        z = self.temporal(x)
        return self.classifier(torch.cat((z.mean(dim=-1), z.amax(dim=-1)), dim=1))




class TBlock(nn.Module):
    """residual dilated temporal block"""
    def __init__(self, c, dil, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, c, 3, padding=dil, dilation=dil, bias=False), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(drop))

    def forward(self, x):
        return x + self.net(x)


class FuseNet(RingNet):
    """inv2 trunk (temporal stem + ring convs, rotation invariant) and IMU branch, plus
         head_emg: classifier on the pooled EMG features only   (the IMU-free path)
         head_imu: classifier on the pooled IMU features only   (training aid / debugging)
         cls:      fused head; tfuse=False: pooled EMG + pooled IMU (as inv2);
                   tfuse=True: per time step [EMG pooled over electrodes ; IMU pooled to the same 32 steps] -> 1x1 conv -> 3 dilated blocks -> pool.
       forward() returns the fused logits and leaves (emg logits, imu logits) in self.side."""
    def __init__(self, width=48, drop=0.3, emg_scale=1.0, imu_scale=np.ones(6), tfuse=False):
        super().__init__('inv', width, drop, emg_scale, imu_scale)
        W = width; self.tfuse = tfuse
        if tfuse:
            C = 64
            self.fuse = nn.Sequential(nn.Conv1d(2 * W + 32, C, 1, bias=False), nn.BatchNorm1d(C), nn.GELU(), TBlock(C, 1), TBlock(C, 2), TBlock(C, 4))
            self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * C, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 6))
        self.head_emg = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * W, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 6))
        self.head_imu = nn.Sequential(nn.Dropout(drop), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 6))
        self.side = None

    def forward(self, emg, imu, aux=False):
        e = CLIP * torch.tanh(emg / (self.emg_scale * CLIP))
        i = CLIP * torch.tanh(imu / (self.imu_scale * CLIP))
        x = self.ring(self.temporal(e.unsqueeze(1)))
        f = torch.cat([x.mean(3), x.amax(3)], 1)
        h = torch.cat([f.mean(2), f.amax(2)], 1)
        zt = self.imu(i)
        z = torch.cat([zt.mean(2), zt.amax(2)], 1)
        if self.tfuse:
            et = torch.cat([x.mean(2), x.amax(2)], 1)
            it = F.adaptive_avg_pool1d(zt, et.shape[2])
            u = self.fuse(torch.cat([et, it], 1))
            ft = torch.cat([u.mean(2), u.amax(2)], 1)
        else:
            ft = torch.cat([h, z], 1)
        self.side = (self.head_emg(h), self.head_imu(z))
        return self.cls(ft)


