# Aura EMG inference

## Kaggle

Attach the Aura competition and the saved model notebook output. Enable GPU and Internet, then run [kaggle_inference.ipynb](kaggle_inference.ipynb). Setup fetches the code from the GitHub main branch and loads the model folder or training archive. The first leaderboard run downloads NVIDIA Kumo-Tabular Large.

Optional inputs are a folder of CSV recordings, NumPy windows, and one replacement model bundle. See [model placement](models/README.md) for local setup and custom bundles.

The leaderboard pipeline uses the EMG and IMU readings from each recording to compute channel scaling, covariance alignment and K6 features across its windows. The four members use training examples and weights. The stacker combines their probabilities. Action IDs group sensor rows and identify the output windows.

For leaderboard predictions, pass a raw competition workbook, a CSV or a directory of recordings to `predict_leaderboard`. Keep a complete recording in each file and use unique action IDs. The function computes the four member probabilities and returns a DataFrame with `action_id` and `gesture`.

```python
from leaderboard_inference import predict_leaderboard

predictions = predict_leaderboard("test.csv")
predictions.to_csv("submission.csv", index=False)
```

The raw CSV needs `action_id`, `t`, `imu_new`, `ch1` through `ch8`, and `ax, ay, az, gx, gy, gz`. Keep each window in time order. The leaderboard path uses `structured-data-models==0.4.0` and `openpyxl` in addition to the inference dependencies.

## Live submission

Install `requirements.txt` in the inference environment and import `predict` from `predict_window.py`. The predictor runs on CPU. Set the model location as described in [model placement](models/README.md).

Upstream K6 attribution and licensing are in [k6_lib/NOTICE.md](k6_lib/NOTICE.md).

## `predict(window=None, folder=None, *, imu=None, cache=True, allow_imu=True)`

**Parameters**

- `window` is one 1.4-second window with at least 50 finite rows. The host interface accepts an array shaped `(n_samples, 8)` with columns `ch1` through `ch8` in v2 sample order. Pass mean-centred EMG. A DataFrame with these named columns can include `emg_new`.
- `imu` is an optional, synchronized array shaped `(n_samples, 6)` in `ax, ay, az, gx, gy, gz` order. A 14-column input array can append these columns after the eight EMG columns. A DataFrame can supply them by name, with optional `t` and `imu_new` columns. Missing, nonfinite, or all-zero IMU selects the EMG-only route. Set `allow_imu=False` to use EMG only regardless of the input columns.
- `cache` defaults to `True`, which stores processed window history in `.aura_window_cache.json` in the current working directory. Pass `cache=False` or `cache=None` for independent windows. Pass `WindowCache("session_001.json")` to choose a file or `WindowCache()` to keep history in memory for one Python process.
- `folder` selects the offline pipeline used to reproduce the decision stage of `submission_k4_s1_p1_kumo_l_stk.csv`. It accepts an arbitrary directory of window probability CSVs. This mode uses its own pipeline and ignores `window`, `imu`, `allow_imu`, and `cache` when given a CSV directory. Each CSV contains the K6, inv2, xgbra, and Kumo-L scores for one window. The live submission includes the frozen stacker and resolver. Use `predict_leaderboard` to score raw recordings.

**Returns** one of `rest`, `fist`, `open`, `point`, `pinch`, or `thumb-up` for a live window. CSV folder mode returns a dictionary from filenames to gestures.

## Route selection

| Inputs available | Pipeline |
| --- | --- |
| EMG, IMU, and cache | Average the B1/NMF-proportions neural slot, split IMU/EMG-RMS XGBoost slot, and causal K6 at equal weight. |
| EMG and IMU | Average the same neural and XGBoost slots at equal weight. |
| EMG and cache | Average F, the Iteration 6 EMG-only XGBoost, and causal K6, then mix 85% of that average with 15% causal spectral prediction. |
| EMG only | Average the F/NMF-proportions neural slot and EMG-only RMS XGBoost at equal weight. |

In the B1 and stateless F neural slots, the original network has 75% weight and the NMF-proportions CNN has 25%. The IMU-enabled XGBoost slot averages the IMU XGBoost and the full-data EMG RMS XGBoost. The joint IMU + RMS experiment saved evaluation probabilities only, so this package uses the available split-slot model. B1 and the original XGBoost members use saved three-seed fold-0 weights. F, the Aura NMF member, the RMS XGBoost, and the causal assets were fitted using the full Aura training set.

## Live examples

```python
import numpy as np
from predict_window import WindowCache, predict

rng = np.random.default_rng(42)
emg = rng.normal(0, 0.01, size=(350, 8)).astype(np.float32)
emg -= emg.mean(axis=0)
imu = rng.normal(0, 0.02, size=(350, 6)).astype(np.float32)
with_imu = np.column_stack((emg, imu))

print(predict(emg))
print(predict(with_imu))
print(predict(emg, imu=imu, cache=WindowCache("session_001.json")))
print(predict(with_imu, cache=False))
print(predict(with_imu, allow_imu=False))
print(predict(with_imu, allow_imu=False, cache=False))
print(predict(emg, cache=False))
```

For named columns, pass a DataFrame. IMU columns are optional.

```python
import pandas as pd

columns = [*(f"ch{i}" for i in range(1, 9)), "ax", "ay", "az", "gx", "gy", "gz"]
print(predict(pd.DataFrame(with_imu, columns=columns), cache=False))
```

`example_usage.py` accepts one window or a batch saved as `.npy`. Use `--no-imu`, `--no-cache`, or both to meet the host's input rules. Use `--cache-file session_001.json` to select a recording-specific file or `--cache` to keep history in RAM for one run.

## Window cache

`WindowCache` stores processed prior windows and their features. The first prediction works with an empty or missing cache. K6 starts with a fixed training-window pool and gradually replaces those references with windows from the current recording. As history grows, the model can better adapt to the recording, so accuracy can improve over time. Accuracy can still vary from window to window. K6's IMU route uses earlier windows with valid IMU, and the spectral member uses at most the most recent 64 prior windows. The current window is saved after a successful prediction.

If the host starts a fresh Python process per prediction and permits window history, use the same writable cache path for every window in one recording. Submit one window at a time in capture order and wait for each prediction to finish before starting the next for that file. Give every recording its own path. The cache adds one entry per successful call, so call it once per window. The parent directory must already exist.

```python
from predict_window import WindowCache, predict

gesture = predict(window, cache=WindowCache("/writable/session_001.json"))
```

The CLI equivalent is `python example_usage.py window.npy --cache-file session_001.json`. To manually clear history, stop predictions and delete `.aura_window_cache.json` from the process's working directory or delete the custom cache file you passed. The next prediction recreates it. From Python, use `WindowCache(".aura_window_cache.json").reset()` or reset the corresponding custom cache object. Clear the default cache between recordings if you reuse the same working directory.

## Leaderboard CSV folder example

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from predict_window import predict

with TemporaryDirectory() as directory:
    folder = Path(directory)
    (folder / "window_001.csv").write_text(
        "member,rest,fist,open,point,pinch,thumb-up\n"
        "k6,0.60,0.08,0.08,0.08,0.08,0.08\n"
        "inv2,0.50,0.10,0.10,0.10,0.10,0.10\n"
        "xgbra,0.40,0.10,0.10,0.10,0.20,0.10\n"
        "kumo_l,0.50,0.10,0.10,0.10,0.10,0.10\n",
        encoding="utf-8",
    )
    print(predict(folder=folder))
```

To process real windows, replace these mock values with the original four members' probability distributions. The CLI equivalent is `python example_usage.py --folder window_probability_csvs`.
