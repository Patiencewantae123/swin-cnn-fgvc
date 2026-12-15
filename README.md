# SwinCNN: Patch-wise CNN Guidance for Swin Transformer in Fine-Grained Bird Classification

Course project on fine-grained visual classification (FGVC) using the CUB-200-2011 dataset.
The model combines a pretrained Swin Transformer with a small patch-wise CNN branch. The CNN
branch produces a spatial class-evidence map that is added to the Swin feature map before
the final classifier.

## Method overview

```
                 ┌──────────────────────────────┐
 Image 384x384 ─►│ Swin-L (ImageNet-22k → 1k)   │──► F_swin (1536 x 12 x 12)
        │        └──────────────────────────────┘          │
        │        ┌──────────────────────────────┐          │
        └───────►│ Patch CNN (32x32, stride 32) │──► M_cnn (200 x 12 x 12)
                 └──────────────────────────────┘          │
                                                           ▼
           GAP + softmax on M_cnn ──► CNN prediction (auxiliary head)
           Top-50 class maps ──► mean over channels ──► tanh ──► A (12 x 12)
                                                           │
                   F_swin + A (broadcast over channels) ◄──┘
                                   │
               3x3 conv, stride 2 ─► GAP ─► Linear ─► 200 classes
```

**Swin branch.** `swin_large_patch4_window12_384` from timm, pretrained on ImageNet-22k and fine-tuned on
ImageNet-1k. The classification head is removed, so the last stage gives a 12 x 12 x 1536 feature map.

**Patch CNN branch.** A single 32 x 32 convolution with stride 32 splits the image into a 12 x 12 grid of
non-overlapping patches and maps each patch to 200 channels (one per class). A ReLU and a 1 x 1 convolution
follow. Global average pooling and softmax over this map give an auxiliary class prediction.

**Fusion.** For each image, the 50 class channels with the highest CNN confidence are selected and averaged
into one 12 x 12 map, which is passed through tanh. This map is added to every channel of the Swin feature
map. A 3 x 3 convolution with stride 2, global average pooling and a linear layer give the final prediction.

**Loss.** Three terms, each divided by the accumulation factor (4).

```
L = CE(main prediction, y) + CE(CNN prediction, y) + MSE(A_cnn, A_swin)
```

`A_swin` is the channel mean of the Swin feature map passed through tanh. The MSE term pushes the CNN
spatial map to agree with where the Swin features are active.

## Repository structure

```
.
├── models/
│   ├── cnn.py          # patch-wise CNN branch
│   ├── swin.py         # Swin-L backbone wrapper (timm)
│   └── swin_cnn.py     # full SwinCNN model and fusion
├── datasets/
│   └── cub.py          # CUB-200-2011 loader with official train/test split
├── train.py            # training script
├── evaluate.py         # test-set evaluation of a saved checkpoint
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

Download CUB-200-2011 and place it like this.

```
<data-root>/
└── CUB_200_2011/
    ├── images/
    ├── images.txt
    ├── image_class_labels.txt
    └── train_test_split.txt
```

The Swin-L pretrained weights are downloaded automatically by timm on the first run.

## Training

```bash
python train.py --data-root /path/to/data --output-dir runs/swin_cnn --device cuda:0
```

| Setting | Value |
|---|---|
| Input size | resize to 510 x 510, crop 384 x 384 |
| Augmentation | random crop, horizontal flip, Gaussian blur (p=0.1), sharpness (p=0.1) |
| Optimizer | SGD, momentum 0.9, weight decay 1e-8 |
| Learning rate | 5e-4, linear warmup for 5 epochs, then cosine decay |
| Batch size | 8, with 4 accumulation steps |
| Epochs | 100 |

The script writes `training_log.csv` (loss and accuracy of both heads for every epoch) and saves
`best_model.pth` whenever the main-head test accuracy improves.

## Evaluation

```bash
python evaluate.py --data-root /path/to/data --checkpoint runs/swin_cnn/best_model.pth
```

## Results

| Model | CUB-200-2011 Top-1 (%) |
|---|---|
| Swin-L baseline | _fill in_ |
| SwinCNN (main head) | _fill in_ |
| SwinCNN (CNN head) | _fill in_ |

## Acknowledgements

The Swin Transformer backbone and pretrained weights come from
[timm](https://github.com/huggingface/pytorch-image-models). Dataset is
[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) (Wah et al., 2011).
