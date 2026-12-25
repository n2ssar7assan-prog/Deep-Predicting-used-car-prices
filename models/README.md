# Checkpoints

The three trained checkpoints are not committed to git. Download them from the
repository's Releases page and drop them in this folder:

- `best_effnet_b0.pth` (15.7 MB) — brand classifier, 18 classes
- `best_image.pth` (1.86 MB) — price model, image + tabular
- `best_tabular.pth` (295 KB) — price model, tabular only

The app loads them at import; without them it will not start.
