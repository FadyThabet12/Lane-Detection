# Lane Detection with Spatial CNN (SCNN)

Lane detection for the *Deep Learning for Self-Driving Cars* course, using Spatial CNN on the TuSimple and CurveLanes datasets.

**Main result: 96.69% lane-level F1 on the TuSimple test set**, with a simple CNN + SCNN trained from zero (no ResNet, no pretrained weights).

## Notebooks and results

| Notebook | Dataset | Model | Evaluated on | Score |
|---|---|---|---|---|
| [`SCNN_TuSimple_simple.ipynb`](notebooks/SCNN_TuSimple_simple.ipynb) · [script](scripts/tusimple_scnn.py) | TuSimple | Simple CNN + SCNN | 2782 test images | **Lane F1 96.69%** |
| [`curvelanes2.ipynb`](notebooks/curvelanes2.ipynb) · [script](scripts/curvelanes_vgg16_scnn.py) | CurveLanes | VGG16 + SCNN + decoder | 2000 hold-out images | Pixel F1 74.95% (90.49% with ±3 px) |
| [`curvelanes_improved_v2_colab_nokey__1_.ipynb`](notebooks/curvelanes_improved_v2_colab_nokey__1_.ipynb) · [script](scripts/curvelanes_scnn_decoder.py) | CurveLanes | Simple CNN + SCNN + decoder | 2000 validation images | Pixel F1 74.57% (90.11% with ±3 px) |
| [`Tre1.ipynb`](notebooks/Tre1.ipynb) · [script](scripts/curvelanes_scnn_baseline.py) | CurveLanes | Simple CNN + SCNN | 500 validation images | Pixel F1 65.81% (85.88% with ±3 px) |

> TuSimple uses a lane-level F1. The CurveLanes notebooks use a pixel-level F1, which is **not** the official CurveLanes metric. The two cannot be compared directly.

## How SCNN works

The feature map is processed slice by slice in four directions (down, up, right, left). Each slice adds `ReLU(Conv(previous slice))` to itself, so visible parts of a lane help find hidden or dashed parts.

```
Image -> CNN backbone -> SCNN (down, up, right, left) -> lane mask (+ lane existence on TuSimple)
```

## Datasets

The datasets are not included in this repository. Check their Kaggle pages for terms of use.

| Dataset | Kaggle | Used |
|---|---|---|
| TuSimple | [manideep1108/tusimple](https://www.kaggle.com/datasets/manideep1108/tusimple) | 3268 train, 358 validation, 2782 test |
| CurveLanes | [bnyadmohammed/curvelanes](https://www.kaggle.com/datasets/bnyadmohammed/curvelanes) | Up to 30,000 train, 2000 validation, 2000 hold-out |

TuSimple split: `label_data_0313.json` + `label_data_0601.json` for training, `label_data_0531.json` for validation, `test_label.json` for testing.

## TuSimple details

- **Input:** top 160 rows cropped, resized to 800 × 288
- **Model:** 4.38M parameters; six lane slots, lane existence head
- **Augmentation:** flip, rotation, shift, scale, brightness, contrast, blur
- **Loss:** weighted cross-entropy + Dice + 0.1 × existence BCE
- **Training:** 60 epochs, batch 8, AdamW (lr 1e-3), warm-up + polynomial decay, mixed precision, gradient clipping, EMA
- **Post-processing:** flip test-time augmentation, degree-3 curve fit, thresholds tuned on validation (existence 0.7, point 0.35)

| Test metric | Value |
|---|---|
| F1 | 96.69% |
| Accuracy | 95.67% |
| False positive rate | 3.72% |
| False negative rate | 2.89% |

A lane is matched if at least 85% of its points are within about 20 px of the label. F1 uses precision = 1 − FP and recall = 1 − FN.

## CurveLanes details

| Item | `curvelanes2` | `curvelanes_improved_v2` | `Tre1` |
|---|---|---|---|
| Input size | 800 × 448 | 800 × 288 (top 35% cropped) | 512 × 288 |
| Parameters | 9.10M | 4.77M | 2.39M |
| Loss | BCE + Dice | BCE (weight 3) + two Dice terms | BCE (weight 3) + Dice |
| Epochs run | 11 of 15 (time limit) | saved output stops in epoch 13 of 15 | 10 |

## Repository layout

```
notebooks/   the original notebooks with their outputs
scripts/     the same code as Python scripts
```

## How to run

To run a script (GPU recommended):

```bash
pip install -r requirements.txt
python scripts/tusimple_scnn.py
```

The scripts were converted from Colab and Kaggle notebooks, so check the data and output paths near the top of each one. Plots open in windows; set `MPLBACKEND=Agg` to skip them on a server.

To run a notebook:

1. Open a notebook in Google Colab or Kaggle and select a **T4 GPU**.
2. Run all cells in order. The notebooks use PyTorch, torchvision, OpenCV, NumPy and Matplotlib.
3. The data comes from Kaggle. Log in or add your own API token if asked, and never commit the token to GitHub.
4. Check the data path at the top of the notebook: `Tre1.ipynb` expects the Kaggle input folder.

For TuSimple, set `USE_DRIVE = True` on Colab to keep checkpoints if the session disconnects.

## Limitations

- TuSimple is mostly highway driving, so the score does not show performance in cities or at night.
- CurveLanes reaches 90% only with the ±3 px tolerance; strict pixel F1 is about 75%.
- `curvelanes_improved_v2` has no saved hold-out result, and the last visualization cell of `Tre1` ends with a shape error.

## Reference

X. Pan, J. Shi, P. Luo, X. Wang, X. Tang. *Spatial As Deep: Spatial CNN for Traffic Scene Understanding.* AAAI 2018.

## Author

[Fady Thabet]
