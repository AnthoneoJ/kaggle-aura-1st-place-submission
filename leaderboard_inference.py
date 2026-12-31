"""Score complete Aura recordings with the four offline leaderboard members."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from leaderboard_features import test_features
from leaderboard_stack import GESTURES, LeaderboardStack
from model_assets import model_root, stacker_folder

ROOT = Path(__file__).resolve().parent
CHANNELS = [f"ch{i}" for i in range(1, 9)] + ["ax", "ay", "az", "gx", "gy", "gz"]
REQUIRED = ["action_id", "t", "imu_new", *CHANNELS]


def read_recordings(source):
    """Read a file or a directory of recordings. Keep windows in input order."""
    source = Path(source)
    paths = sorted(source.iterdir()) if source.is_dir() else [source]
    recordings = []
    seen = set()
    for path in paths:
        if not path.is_file():
            continue
        if path.name.lower().endswith((".csv", ".csv.gz")):
            frame = pd.read_csv(path, dtype={"action_id": str},
                                usecols=lambda name: name in REQUIRED)
        elif path.suffix.lower() == ".xlsx":
            with pd.ExcelFile(path) as book:
                frame = book.parse("multimodal" if "multimodal" in book.sheet_names else 0,
                                   usecols=lambda name: name in REQUIRED)
        else:
            continue
        missing = set(REQUIRED) - set(frame)
        if missing:
            raise ValueError(f"{path.name} is missing {sorted(missing)}")
        if frame.empty or frame.action_id.isna().any():
            raise ValueError(f"{path.name} needs a nonempty action_id on every row")
        frame["action_id"] = frame.action_id.astype(str)
        if not np.isfinite(frame[REQUIRED[1:]].to_numpy(dtype=float)).all():
            raise ValueError(f"{path.name} contains missing or nonfinite sensor data")
        for action, block in frame.groupby("action_id", sort=False):
            if action in seen:
                raise ValueError(f"Duplicate action_id across recordings: {action}")
            if len(block) < 50 or not block.t.is_monotonic_increasing:
                raise ValueError(f"{action} needs at least 50 rows in time order")
            seen.add(action)
        recordings.append(frame)
    if not recordings:
        raise ValueError(f"No recordings found in {source}")
    return recordings


def prepare_windows(recordings):
    ids, windows, files = [], [], []
    for file, frame in enumerate(recordings):
        for action, block in frame.groupby("action_id", sort=False):
            values = block[CHANNELS].to_numpy(dtype=np.float64)
            windows.append(values - values.mean(0, keepdims=True))
            ids.append(action)
            files.append(file)
    return ids, windows, np.asarray(files)


def score_trees(features, folder):
    from xgboost import XGBClassifier

    scores = []
    for seed in range(5):
        model = XGBClassifier()
        model.load_model(folder / f"xgbra_s{seed}.json")
        scores.append(model.predict_proba(features))
    return np.mean(scores, axis=0)


def score_k6(recordings, folder):
    library = str(ROOT / "k6_lib")
    if library not in sys.path:
        sys.path.insert(0, library)
    import aura_io
    import batch_solution as batch
    import cov_feats
    import cov_ms
    import csp_feats
    import feats3
    import source_weighted

    emg, imu, files = [], [], []
    for file, frame in enumerate(recordings):
        for _, block in frame.groupby("action_id", sort=False):
            emg.append(aura_io.centre(aura_io.emg_from_block(block)))
            imu.append(aura_io.centre(aura_io.imu_from_block(block)))
            files.append(file)
    emg, imu, files = np.stack(emg), np.stack(imu), np.asarray(files)
    scaled = cov_feats.scale_tc(emg, files, clip=8.0)
    bands = []
    for band in csp_feats.BANDS:
        signals = csp_feats.band_signals(scaled, [band])[band]
        aligned = csp_feats.file_align(signals, files)
        bands.append(np.einsum("nti,ntj->nij", aligned, aligned) / aligned.shape[1])
    test = {
        "H": batch.ranknorm(feats3.build(emg, imu).to_numpy("float32"), files),
        "R": batch.ranknorm(cov_feats.build_both(scaled, files, trace_norm=False).to_numpy("float32"), files),
        "M": batch.ranknorm(cov_ms.build(scaled, files).to_numpy("float32"), files),
        "C": np.stack(bands, axis=1),
        "g": files + 1000,
        "batch": files + 1000,
    }
    with np.load(folder / "k6tr_orig_ch_c8.npz", allow_pickle=False) as data:
        training = dict(data)
    sessions = np.unique(training["g"])
    scores = []
    for split in range(4):
        folds = np.array_split(np.random.default_rng(split).permutation(sessions), 14)
        predictions = []
        for held in folds:
            keep = ~np.isin(training["g"], held)
            train = {key: values[keep] for key, values in training.items()}
            predictions.append(source_weighted.predict(train, test))
        scores.append(np.mean(predictions, axis=0))
    return np.mean(scores, axis=0)


def predict_leaderboard(source, *, return_scores=False):
    """Predict gestures from raw CSVs or competition workbooks."""
    import torch
    from leaderboard_ring import score_ring
    from leaderboard_kumo import score_kumo

    recordings = read_recordings(source)
    ids, windows, files = prepare_windows(recordings)
    assets = model_root() / "leaderboard_training"
    if not assets.is_dir():
        raise FileNotFoundError(f"Missing {assets}. See models/README.md.")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    features = test_features(windows, files)
    print("Scoring XGBoost and inv2")
    trees = score_trees(features, assets / "folds/models_v9")
    ring = score_ring(windows, assets / "ring/models_v9train2", device)
    print("Scoring K6 across 56 folds")
    kernel = score_k6(recordings, assets / "kernel")
    print("Scoring Kumo-L across 56 contexts")
    kumo = score_kumo(features, assets / "kumo_large/k4_contexts.npz", device)
    scores = np.stack([kernel, ring, trees, kumo], axis=1)
    labels = LeaderboardStack(stacker_folder()).predict_labels(scores)
    result = pd.DataFrame({"action_id": ids, "gesture": np.asarray(GESTURES)[labels]})
    return (result, scores) if return_scores else result
