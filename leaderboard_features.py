"""Test features from the Aura leaderboard training notebook (v9)."""
import numpy as np
from scipy import signal

L_STORE, L_IN = 288, 256
BP = signal.butter(4, [0.08, 0.44], btype='bandpass', fs=1.0, output='sos')
EPS = 1e-9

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

BP1 = signal.butter(4, [0.08, 0.20], btype='bandpass', fs=1.0, output='sos')
BP2 = signal.butter(4, [0.20, 0.44], btype='bandpass', fs=1.0, output='sos')
KEYS = ['zc', 'ssc', 'mob', 'cmp', 'lr', 'lm', 'lw', 'cov', 'cov1', 'cov2', 'E']

def normcov(x):
    c = x.T @ x / len(x)
    return c / (np.trace(c) + EPS) + 1e-6 * np.eye(8)

def feats(w):
    n = len(w)
    emg, imu = w[:, :8], w[:, 8:]
    xd = signal.detrend(emg, axis=0)
    xn = adaptive_notch(xd)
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
    return zc, ssc, mob, cmp_, np.log(rms), np.log(mav), np.log(wl), cov, cov1, cov2, E

IU0, IU1 = np.triu_indices(8, 1)
TS_IU = np.triu_indices(8)
TS_W = np.where(TS_IU[0] == TS_IU[1], 1.0, np.sqrt(2.0))

def _sym_fun(C, fn):
    w, v = np.linalg.eigh(C)
    return (v * fn(w)[..., None, :]) @ np.swapaxes(v, -1, -2)

def ts_transform(covs, isq):
    S = _sym_fun(isq @ covs.astype(np.float64) @ isq, np.log)
    return (S[:, TS_IU[0], TS_IU[1]] * TS_W).astype(np.float32)

def corr_of(cov):
    dg = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    return cov / (dg[:, :, None] * dg[:, None, :])

def make_X(d, ISQ):
    lr, lm, lw = d['lr'], d['lm'], d['lw']
    parts = [np.hstack([d['zc'], d['ssc'], d['mob'], d['cmp'], lr - lr.mean(1, keepdims=True),
                        lm - lm.mean(1, keepdims=True), lw - lw.mean(1, keepdims=True)]),
             np.hstack([lr, lm, lw]), corr_of(d['cov'])[:, IU0, IU1], ts_transform(d['cov'], ISQ['cov']),
             ts_transform(d['cov1'], ISQ['cov1']), ts_transform(d['cov2'], ISQ['cov2']), d['E']]
    return np.hstack(parts).astype(np.float32)

def apply_gain(d, glog):
    out = dict(d)
    for k in ('lr', 'lm', 'lw'):
        out[k] = d[k] + glog
    g = np.exp(glog)
    for k in ('cov', 'cov1', 'cov2'):
        c_ = d[k] * g[:, :, None] * g[:, None, :]
        out[k] = (c_ / np.trace(c_, axis1=1, axis2=2)[:, None, None]).astype(np.float32)
    return out

def isq_of(M):
    return _sym_fun(M.astype(np.float64), lambda w: 1.0 / np.sqrt(np.maximum(w, 1e-12)))


def test_features(windows, files):
    rows = [feats(w) for w in windows]
    data = {name: np.asarray(values, dtype=np.float32)
            for name, values in zip(KEYS, zip(*rows))}
    std = np.asarray([w[:, :8].std(0) for w in windows], dtype=np.float32)
    groups, index = np.unique(files, return_inverse=True)
    gains = np.stack([-np.log(np.median(std[files == g], 0) + 1e-9) for g in groups])
    scaled = apply_gain(data, gains[index])
    alignment = {}
    for key in ('cov', 'cov1', 'cov2'):
        means = np.stack([scaled[key][files == g].mean(0) for g in groups])
        alignment[key] = isq_of(means)[index]
    return make_X(scaled, alignment)
