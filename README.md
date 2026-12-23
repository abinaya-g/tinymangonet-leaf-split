# TinyMangoNet: grouped-split and INT8 experiments

Code for the leakage audit, the hash-grouped and leaf-grouped splits, and the FP32 / INT8 evaluation of
"A TinyML Oriented Depthwise Separable Network for Mango Leaf Disease and Pest Damage Classification with Leakage Aware Evaluation".
The original notebook is at https://github.com/psundaravadivel/MangoDB.

## Data
Kaggle `aryashah2k/mango-leaf-disease-dataset` (CC BY-NC 4.0), unzipped to `data/img/` with one folder per class. No images are stored here.

## Run order (local, CPU)
| Step | Script | Output |
|---|---|---|
| 1 | `audit.py` | SHA-256, perceptual hashes, primary split: `manifest.csv`, `pairs10.csv` |
| 2 | `gsplit.py` | hash-grouped split: `manifest_g.csv` |
| 3 | `orbm.py` (uses `mask.py`) | leaf-masked ORB matching: `orbm.csv` |
| 4 | `strictm.py` | leaf groups: `strictm.csv` |
| 5 | `folds.py` | five leaf-grouped folds: `folds.csv` |

## Training (Kaggle GPU script kernels, split assignments embedded)
`train_primary_split.py`, `train_hash_grouped_split.py`, `train_leaf_grouped_folds.py`.
The leaf-grouped script monitors early stopping from epoch 10; monitored from the first epoch, two folds stayed at chance level.

## Environment
Python 3.10 (local) and 3.13 (Kaggle), TensorFlow 2.21.0 for training, scikit-learn, ImageHash, OpenCV, pandas, NumPy, Pillow.
Training runs are not bit-reproducible, so repeated runs differ slightly.
