"""Run the Aura live model on a NumPy file containing consecutive windows."""
import argparse
from pathlib import Path

import numpy as np

from predict_window import WindowCache, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path, nargs="?", help="NumPy .npy window or batch with 8 EMG or 14 EMG + IMU columns")
    parser.add_argument("--folder", type=Path, help="Leaderboard window probability CSV directory")
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--cache", action="store_true", help="Keep ordered history in RAM during this run")
    history.add_argument("--cache-file", type=Path, help="Reuse a local JSON history across invocations")
    history.add_argument("--no-cache", action="store_true", help="Predict independently without reading or writing history")
    parser.add_argument("--no-imu", action="store_true", help="Disable IMU with the routed live package")
    args = parser.parse_args()
    if args.folder is not None:
        for filename, gesture in predict(folder=args.folder).items():
            print(f"{filename}: {gesture}")
        return
    if args.windows is None:
        parser.error("Supply a NumPy window file or --folder")
    windows = np.load(args.windows, allow_pickle=False)
    if windows.ndim == 2:
        windows = windows[None]
    if windows.ndim != 3:
        parser.error("Expected a 2-D window or 3-D batch")
    options = {}
    if args.no_cache:
        options["cache"] = False
    elif args.cache or args.cache_file is not None:
        options["cache"] = WindowCache(args.cache_file)
    if args.no_imu:
        options["allow_imu"] = False
    for i, window in enumerate(windows):
        gesture = predict(window, **options)
        print(f"{i}: {gesture}")


if __name__ == "__main__":
    main()
