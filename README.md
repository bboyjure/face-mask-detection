# Face Mask Detection

Classifies face images as **with mask** or **without mask**, using transfer learning on a frozen VGG16 (ImageNet) base with Keras and TensorFlow.

## Results

| Split | Images | Accuracy | Loss |
|---|---|---|---|
| Validation | 800 | 99.4% | 0.022 |
| Test | 992 | 98.7% | 0.033 |

## Model

`180×180 image → augmentation (flip, rotation, zoom) → VGG16 → global average pooling → dropout 0.3 → sigmoid`

Trained with Adam and binary cross-entropy, using `ReduceLROnPlateau` and `EarlyStopping`.

## Setup

Requires Python 3.13+, [uv](https://docs.astral.sh/uv/) and, for the GPU, an NVIDIA card.

```bash
uv sync
uv run jupyter lab train.ipynb
```

## Data

The dataset is not included. Put the images here (10,000 were used for training):

```
data/
├── Train/{WithMask,WithoutMask}
├── Validation/{WithMask,WithoutMask}
└── Test/{WithMask,WithoutMask}
```
