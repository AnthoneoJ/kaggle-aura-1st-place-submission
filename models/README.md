# Model files

For Kaggle, attach the saved model notebook output. Setup detects a folder containing `aura_models.json` or a training output containing `aura_complete_submission_materials.zip`. The model folder keeps live weights in `submission/models/` and leaderboard assets in `leaderboard_training/`.

For local use, set `AURA_MODEL_ROOT` to the directory containing these two folders before importing the predictors. For live inference alone, you can also place the 25 live files directly in this directory beside this README.

The original model bundle uses the stacker in `leaderboard_kumo_l/` in the GitHub checkout. The loader checks the SHA-256 hashes in the manifest and the compatible release. NVIDIA Kumo-Tabular Large downloads on first use.

For a custom bundle, keep the same layout and include the matching stacker at `submission/leaderboard_kumo_l/stacker.npz`. Set `kind` to `custom` in the manifest and regenerate the hashes, including the custom stacker. A complete training notebook output with its own stacker also works without a manifest. Attach one replacement bundle at a time.

Keep saved scores and verification references in a separate private input.
