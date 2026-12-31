"""Resolve external Aura weights and validate a complete inference bundle."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RELEASE = "v1.1.0"
MANIFEST = "aura_models.json"
ARCHIVE = "aura_complete_submission_materials.zip"
ORIGINAL_STACKER = ROOT / "leaderboard_kumo_l"
TRAINING_STACKER = "5c78553a4b65a1c44db45ebe992eef20d310f3bddc2a18be9dea5b232c1582b3"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_root():
    return Path(os.environ.get("AURA_MODEL_ROOT", ROOT)).resolve()


def live_folder():
    root = model_root()
    folder = root / "submission/models"
    if not folder.is_dir():
        folder = root / "models"
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"Missing live models in {folder}. See models/README.md.")
    return folder


def stacker_folder():
    root = model_root()
    manifest = root / MANIFEST
    if manifest.is_file():
        kind = json.loads(manifest.read_text(encoding="utf-8"))["kind"]
        return root / "submission/leaderboard_kumo_l" if kind == "custom" else ORIGINAL_STACKER
    candidate = root / "submission/leaderboard_kumo_l/stacker.npz"
    if candidate.is_file() and digest(candidate) != TRAINING_STACKER:
        return candidate.parent
    return ORIGINAL_STACKER


def required_paths(root):
    config = json.loads((root / "submission/models/config.json").read_text(encoding="utf-8"))
    names = ["config.json", "whitening.npz", "fold_whitening.npz", "nmf.joblib",
             "k6_emg.npz", "k6_imu.npz", "spectral.npz"]
    for seed in config["seeds"]:
        names.extend(f"{name}_{seed}.pt" for name in ("f", "b1", "gesture"))
        names.extend(f"{name}_{seed}.json" for name in ("xgb", "imu_xgb", "cache_emg_xgb"))
    paths = [f"submission/models/{name}" for name in names]
    paths.extend(f"leaderboard_training/ring/models_v9train2/f{s}/base_fold{f:02d}_s0.pt"
                 for s in range(4) for f in range(14))
    paths.extend(f"leaderboard_training/folds/models_v9/xgbra_s{s}.json" for s in range(5))
    paths.extend(["leaderboard_training/kernel/k6tr_orig_ch_c8.npz",
                  "leaderboard_training/kumo_large/k4_contexts.npz"])
    return paths


def validate_bundle(root):
    config = root / "submission/models/config.json"
    if not config.is_file():
        raise FileNotFoundError(f"Missing {config}")
    paths = required_paths(root)
    manifest = root / MANIFEST
    if manifest.is_file():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["release"] != RELEASE or info["kind"] not in ("original", "custom"):
            raise ValueError(f"Unsupported model bundle in {root}. Expected release {RELEASE}.")
        if info["kind"] == "custom":
            paths.append("submission/leaderboard_kumo_l/stacker.npz")
        checksums = info["sha256"]
    else:
        checksums = None
        paths.append("submission/leaderboard_kumo_l/stacker.npz")
    missing = [name for name in paths if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {root}: {missing}")
    if checksums is not None:
        for name in paths:
            if digest(root / name) != checksums.get(name):
                raise ValueError(f"Model checksum mismatch: {name}")
        if info["kind"] == "original" and digest(ORIGINAL_STACKER / "stacker.npz") != info["stacker_sha256"]:
            raise ValueError("The GitHub stacker does not match this bundle.")


def unpack_models(path, destination):
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        for name in (MANIFEST, "submission/models/config.json", "submission/leaderboard_kumo_l/stacker.npz"):
            if name in names:
                archive.extract(name, destination)
        for name in required_paths(destination):
            if name in names:
                archive.extract(name, destination)
    return destination


def select_bundle(inputs, work):
    inputs = Path(inputs)
    roots = {p.parents[2] for p in inputs.rglob("submission/models/config.json")
             if (p.parents[2] / "leaderboard_training").is_dir()}
    roots.update(p.parent for p in inputs.rglob(MANIFEST))
    archives = [p for p in inputs.rglob(ARCHIVE)
                if p.parent not in roots and p.with_suffix("") not in roots]
    choices = []
    for root in sorted(roots):
        manifest = root / MANIFEST
        original = manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8"))["kind"] == "original"
        choices.append((root, original))
    for path in archives:
        with ZipFile(path) as archive:
            original = MANIFEST in archive.namelist() and json.loads(archive.read(MANIFEST))["kind"] == "original"
        choices.append((path, original))
    candidates = [p for p, original in choices if not original] or [p for p, _ in choices]
    if not candidates:
        raise FileNotFoundError("Attach the Aura model notebook output or a compatible training archive.")
    if len(candidates) > 1:
        raise ValueError(f"Keep one model bundle attached: {candidates}")
    selected = candidates[0]
    root = unpack_models(selected, Path(tempfile.mkdtemp(dir=work))) if selected.is_file() else selected
    validate_bundle(root)
    os.environ["AURA_MODEL_ROOT"] = str(root.resolve())
    print("Models", selected)
    print("Stacker", stacker_folder())
    return root
