# SwinCNN: Patch-wise CNN Guidance for Swin Transformer

Course project on fine-grained visual classification (FGVC), Department of Computer Engineering, Chosun University.
A pretrained Swin Transformer is combined with a small patch-wise CNN that scores every image patch for every class;
the resulting class-evidence map is added to the Swin features before the classifier. Evaluated on CUB-200-2011,
NA-Birds, Stanford Dogs and Oxford Flowers-102.

<p align="center"><img src="figures/fine_grained_examples.jpg" width="520" alt="Examples of fine-grained bird images"></p>
<p align="center"><em>Fine-grained classes differ in small details (Brewer vs. Rusty Blackbird, Song vs. Savannah
Sparrow), while images of one class can look very different (Black-footed Albatross).</em></p>

## Team

| Member | Contribution |
|---|---|
| Md Al Amin | Proposed the localized receptive field-wise learning idea, designed the patch-wise feature representation module and fusion block, and implemented the main model |
| Gichuhi Patience Wangui | Ran experiments on the four fine-grained datasets, carried out the ablation study with ViT and Swin backbones, and compared results with previous methods |
| Laura Akinyi | Generated the Grad-CAM visualizations, analyzed per-category performance on CUB-200-2011, and prepared the slides and GitHub repository |

## SwinCNN in plain words

**The task.** Tell apart classes that look almost the same, as in the pairs above. SwinCNN was tested on four
collections of photos:

<table>
<tr>
<td align="center"><img src="figures/dataset_examples/cub.jpg" height="150" alt="A bird from CUB-200-2011"><br><b>CUB-200-2011</b><br>200 bird species</td>
<td align="center"><img src="figures/dataset_examples/nabirds.jpg" height="150" alt="A bird of prey from NA-Birds"><br><b>NA-Birds</b><br>555 classes of North American birds</td>
<td align="center"><img src="figures/dataset_examples/dogs.jpg" height="150" alt="A dog from Stanford Dogs"><br><b>Stanford Dogs</b><br>120 dog breeds</td>
<td align="center"><img src="figures/dataset_examples/flowers.jpg" height="150" alt="Flowers from Oxford Flowers-102"><br><b>Oxford Flowers-102</b><br>102 kinds of flowers</td>
</tr>
</table>

**How SwinCNN looks at a photo.** Like a birdwatcher, it combines the overall shape with small field marks:

<p align="center"><img src="simulation/how_it_works.png" width="900" alt="Animated walk-through in seven steps: look-alike birds, dogs and flowers; a bird photo; the photo cut into a 12 by 12 grid; the clue map of the patch-wise CNN; the Swin Transformer reading the whole photo; both views combined; the Grad-CAM heat map of the decision"></p>

1. **Cut the photo into squares:** 384 × 384 pixels, a 12 × 12 grid of 144 squares.
2. **Score every square:** a small CNN scores each square on its own for every class (bird species, dog breed or
   flower), giving a map of where the clues are.
3. **See the whole picture:** a Swin Transformer, pretrained on millions of images, describes each square in the
   context of the whole photo.
4. **Combine both views:** the clue maps of the most likely classes are averaged into one "where to look" map and
   added to the Swin description, so squares with clues count for more.
5. **Decide:** a last layer gives one score per class; the highest wins.

Training uses three losses: one for the final answer, one for the small CNN's own guess, and one that keeps the "where
to look" map in line with where the Swin features are strong.

**Where does it look?** Grad-CAM heat maps show which parts of a photo a decision relied on (red: most). In these
examples from the presentation, SwinCNN's maps (rows *Proposed*) fall more on the bird, dog or flower, while the
baseline's often spread to the background:

![Grad-CAM of the baseline and of SwinCNN on birds, dogs and flowers](figures/gradcam_comparison.jpg)

**Try it yourself.** The [interactive simulator](simulation/) steps through the model on a bird, dog or flower, with a
plain-language explanation and the tensor shapes at every step. Open `simulation/index.html`, or run
`python simulation/server.py` (`py` on Windows); with a trained checkpoint it shows real predictions and Grad-CAM.
Details: [simulation/README.md](simulation/README.md).

<table>
<tr>
<td><img src="simulation/screenshots/02_where_to_look_dog.png" alt="Simulator, step 5: the where-to-look map on a dog"></td>
<td><img src="simulation/screenshots/04_head_conv_coverage_bird.png" alt="Simulator, step 9: cells read by the head convolution"></td>
</tr>
<tr>
<td align="center"><em>Step 5: "where to look" map on a dog (simulated values)</em></td>
<td align="center"><em>Step 9: cells read by the head convolution; hatched cells are never read</em></td>
</tr>
</table>

## Method overview

![SwinCNN architecture](figures/architecture.jpg)
*Proposed architecture (Fig. 4 of the presentation). L<sub>C</sub>: classification loss, L<sub>P</sub>: patch
representation loss, L<sub>A</sub>: alignment loss.*

The code follows the diagram below: the auxiliary head pools the raw class maps, and tanh is applied to the averaged
top-50 map that goes into the fusion block.

```
                 ┌──────────────────────────────┐
 Image 384x384 ─►│ Swin-L (ImageNet-22k → 1k)   │──► F_swin (1536 x 12 x 12)
        │        └──────────────────────────────┘          │
        │        ┌──────────────────────────────┐          │
        └───────►│ Patch CNN (32x32, stride 32) │──► M_cnn (200 x 12 x 12)
                 └──────────────────────────────┘          │
                                                           ▼
           GAP on M_cnn ──► CNN logits (auxiliary head)
           Top-50 class maps ──► channel mean ──► tanh ──► A (12 x 12)
                                                           │
                   F_swin + A (broadcast over channels) ◄──┘
                                   │
               3x3 conv, stride 2 ─► GAP ─► Linear ─► 200 classes
```

- **Backbone:** `swin_large_patch4_window12_384` from timm (ImageNet-22k pretraining, ImageNet-1k fine-tuning) without
  its head, giving a 12 × 12 × 1536 map. Ablations: Swin-B (`--backbone swin_b`, 12 × 12 × 1024) and ViT-B/16
  (`--backbone vit_b`, 24 × 24 × 768).
- **Patch CNN:** one convolution with kernel size = stride = backbone stride (32 for Swin, 16 for ViT-B/16), a ReLU and
  a 1 × 1 convolution: one channel per class on the backbone's grid. Global average pooling gives the auxiliary logits.
- **Fusion:** the 50 most confident class maps are averaged, passed through tanh and added to every backbone channel;
  a 3 × 3 convolution (stride 2), global average pooling and a linear layer classify.
- **Loss:** three terms; each batch loss is divided by the number of accumulation steps (4).

```
L = L_C + L_P + L_A
L_C = CE(main prediction, y)
L_P = CE(CNN prediction, y)
L_A = MSE(A_cnn, A_swin),  A_swin = tanh(channel mean of the backbone map)
```

L<sub>A</sub> is not detached, so it also sends gradient into the backbone.

## Contributions

1. **Localized receptive field-wise learning** ([models/cnn.py](models/cnn.py)): every 32 × 32 patch is scored for every
   class from its own pixels only, and the pooled scores are trained as a classifier of their own (L<sub>P</sub>).
   0.65M parameters, 0.3% of the 217.4M model.
2. **Patch-wise guidance of the Swin features** ([models/swin_cnn.py](models/swin_cnn.py)): the evidence map is added
   to the Swin features before the head. The head is linear, so the map shifts the class scores by a term that depends
   on the map alone ([analysis](simulation/README.md#analysis-of-the-fusion)).
3. **Local–global alignment** (`compute_loss` in [train.py](train.py)): L<sub>A</sub> ties the evidence map to the Swin
   activation map and shapes both branches during training.
4. **Interpretability:** the 12 × 12 evidence map can be shown next to Grad-CAM (Fig. 5, [visualize.py](visualize.py)).
5. **Simulator** ([simulation/](simulation/)): interactive walk-through of every step, optionally with a trained model.

## Repository structure

```
.
├── models/
│   ├── __init__.py      # build_model and load_checkpoint
│   ├── cnn.py           # patch-wise CNN branch
│   ├── swin.py          # Swin-L / Swin-B backbone (timm)
│   ├── vit.py           # ViT-B/16 backbone (timm), for the ablation
│   └── swin_cnn.py      # SwinCNN: fusion and ablation switches
├── datasets/            # loaders for the four datasets, shared transforms
├── train.py             # training
├── evaluate.py          # test accuracy and per-category report
├── visualize.py         # patch-wise maps and Grad-CAM
├── simulation/          # interactive simulator and the animation above
├── figures/             # figures of the presentation
├── 2026_improvements/   # notes on a planned upgrade (see below)
├── verify.py, plot_results.py, scripts/, tests/   # tools of that upgrade
└── requirements.txt
```

> **2026 improvements.** [2026_improvements/](2026_improvements/README.md) describes an upgrade: validation-based model
> selection, Hugging Face datasets, new fusion modes, a metrics suite and run verification. Its packages (`fgvc_data/`,
> `training/`, `evaluation/`, `analysis/`, `utils/`) are not in this repository yet, so `verify.py`,
> `plot_results.py`, `scripts/` and `tests/` do not run. The commands below are those of the current code.

## Setup

```bash
git clone https://github.com/alamin852369/swin-cnn-fgvc.git
cd swin-cnn-fgvc
pip install -r requirements.txt
```

Place the datasets you need under one data root:

```
<data-root>/
├── CUB_200_2011/           # images/, images.txt, classes.txt, image_class_labels.txt, train_test_split.txt
├── nabirds/                # same file layout as CUB_200_2011
├── StanfordDogs/           # Images/ from images.tar; train_list.mat, test_list.mat from lists.tar
└── flowers-102/            # downloaded by torchvision on first use
```

| `--dataset` | Dataset | Classes | Train | Test |
|---|---|---|---|---|
| `cub` | CUB-200-2011 | 200 | 5,994 | 5,794 |
| `nabirds` | NA-Birds | 555 | 23,929 | 24,633 |
| `dogs` | Stanford Dogs | 120 | 12,000 | 8,580 |
| `flowers` | Oxford Flowers-102 | 102 | 1,020 | 6,149 |

Official splits; for Oxford Flowers-102 only the official training split is used for training. Backbone weights are
downloaded by timm on the first run.

## Training

```bash
python train.py --data-root /path/to/data --dataset cub --output-dir runs/cub_swin_cnn --device cuda:0
```

| Result | Flags |
|---|---|
| Table 2: SwinCNN on each dataset | `--dataset cub`, `nabirds`, `dogs` or `flowers` |
| Table 5: Swin backbone only | `--no-patch-module --no-fusion-conv` |
| Table 5: + patch-wise module and addition | `--no-fusion-conv` |
| Table 5: full SwinCNN | no extra flags |
| Not in Table 5: + fusion conv, without the patch-wise module | `--no-patch-module` |
| Table 4: the same rows with ViT | add `--backbone vit_b` |
| Table 3: per-category comparison | train the Swin-only baseline and SwinCNN on CUB, then `evaluate.py --per-category` on both |
| Figs. 5 and 6 | `visualize.py`, see [Visualization](#visualization) |

| Setting | Value |
|---|---|
| Input size | resize to 510 × 510, crop 384 × 384 |
| Augmentation | random crop, horizontal flip, Gaussian blur (p=0.1), sharpness (p=0.1) |
| Optimizer | SGD, momentum 0.9, weight decay 1e-8 |
| Learning rate | 5e-4, 5 epochs linear warmup, cosine decay to 0, updated every optimizer step |
| Batch size | 8, 4 accumulation steps (effective 32) |
| Epochs | 100 |
| Seed | 0 (`--seed`) |

Outputs: `training_log.csv` (loss and accuracy of both heads per epoch) and `best_model.pth`, saved whenever the
main-head test accuracy improves. The checkpoint stores the dataset and model settings.

## Evaluation

```bash
python evaluate.py --data-root /path/to/data --checkpoint runs/cub_swin_cnn/best_model.pth --per-category
```

`--per-category` adds precision, recall and F1 per generic CUB-200-2011 category (Table 3). Classes are grouped by the
last word of their name (`Acadian_Flycatcher` → Flycatcher). Precision: correct predictions / test images predicted as
any class of the category; recall: correct predictions / test images of the category. `--groups` selects other
categories. Checkpoints of the original code are read as CUB-200-2011, Swin-L, full model.

## Visualization

`visualize.py` draws the patch-wise map (averaged top-50 class map, strongest cell in red) and Grad-CAM of the
predicted class on the backbone map.

```bash
# Fig. 5: input, patch-wise map and Grad-CAM of one model
python visualize.py --checkpoints runs/cub_swin_cnn/best_model.pth --images img1.jpg img2.jpg --output fig5.png

# Fig. 6: Grad-CAM of the baseline and of SwinCNN on the same images
python visualize.py --checkpoints runs/cub_swin_only/best_model.pth runs/cub_swin_cnn/best_model.pth \
    --names Baseline Proposed --no-patch-maps --images img1.jpg img2.jpg --output fig6.png
```

## Results

Top-1 accuracy (%) on the test split, as reported in the final presentation.

> Obtained with the original training code, which chose the epoch by test accuracy (optimistic) and predates the fixes
> to gradient accumulation, the learning-rate schedule and the auxiliary loss; one run per setting. Retraining with the
> current `train.py` will not give exactly these numbers. The presentation does not name the ViT of Table 4; this code
> uses ViT-B/16 at 384 × 384 (`vit_base_patch16_384.augreg_in21k_ft_in1k`).

| Dataset | Classes | Train | Test | Best previous result (method) | SwinCNN |
|---|---|---|---|---|---|
| CUB-200-2011 | 200 | 5,994 | 5,794 | 91.8 (CAP, IELT, MP-FGVC) | **92.3** |
| Stanford Dogs | 120 | 12,000 | 8,580 | 91.8 (IELT) | **93.2** |
| NA-Birds | 555 | 23,929 | 24,633 | 91.5 (FFVT) | **91.8** |
| Oxford Flowers-102 | 102 | 1,020 | 6,149 | 99.6 (IELT) | **99.6** |

<details>
<summary>Full comparison with previous methods</summary>

| Method | Year | CUB-200-2011 | Stanford Dogs | NA-Birds | Oxford Flowers-102 |
|---|---|---|---|---|---|
| CIN | 2020 | 88.1 | 87.6 | – | |
| MRDMN | 2021 | 88.8 | – | 89.1 | |
| FDL | 2020 | 89.1 | – | 84.9 | |
| PMG | 2020 | 89.6 | – | – | |
| FBSD | 2021 | 89.8 | 88.1 | – | |
| MSHQP | 2022 | 89.0 | 90.4 | – | |
| GHRD | 2021 | – | – | 88.0 | |
| API-Net | 2020 | 90.0 | 90.3 | 88.1 | |
| PRIS | 2022 | 90.0 | 90.7 | 88.4 | |
| CAL | 2021 | 90.6 | 88.7 | – | |
| CCFR | 2021 | 91.1 | – | – | |
| FFVT | 2021 | 91.6 | – | 91.5 | |
| TransFG | 2022 | 91.7 | 90.6 | 90.8 | |
| MC-Loss | 2020 | – | – | – | 97.7 |
| Grafit | 2021 | – | – | – | 99.1 |
| CvT | 2021 | – | – | – | 99.5 |
| CAP | 2021 | 91.8 | – | 91.0 | – |
| IELT | 2023 | 91.8 | 91.8 | 90.8 | 99.6 |
| TransIFC | 2023 | 91.0 | – | 90.9 | |
| GDSMP | 2023 | 89.9 | – | 89.0 | |
| MP-FGVC | 2024 | 91.8 | 91.0 | 91.0 | |
| FAL-ViT | 2025 | 91.7 | 91.1 | 91.1 | |
| **SwinCNN (ours)** | – | **92.3** | **93.2** | **91.8** | **99.6** |

</details>

**Reading the results.** One standard error of a test accuracy is 0.35 points on CUB-200-2011, 0.27 on Stanford Dogs
and 0.17 on NA-Birds. The margins over the best previous result are under two standard errors on CUB-200-2011 (+0.5)
and NA-Birds (+0.3), about five on Stanford Dogs (+1.4), and zero on Oxford Flowers-102.

### Ablation on CUB-200-2011

| Backbone | Patch-wise module | Fusion: addition | Fusion: conv layer | Accuracy (%) |
|---|:-:|:-:|:-:|---|
| Swin | ✗ | ✗ | ✗ | 91.90 |
| Swin | ✓ | ✓ | ✗ | 91.60 |
| Swin | ✓ | ✓ | ✓ | **92.30** (+0.40) |
| ViT | ✗ | ✗ | ✗ | 90.30 |
| ViT | ✓ | ✓ | ✗ | 90.15 |
| ViT | ✓ | ✓ | ✓ | **91.00** (+0.70) |

The patch-wise map without the fusion convolution lowers accuracy on both backbones; the gain needs the convolution.
The convolution has 21.2M parameters, about 32 times the patch-wise branch, and the table has no row with the
convolution but without the patch-wise branch (`train.py --no-patch-module`), so the +0.40 cannot yet be attributed
to the patch-wise branch.

### Per-category results on CUB-200-2011

Baseline vs. SwinCNN on seven generic bird categories; "Images" is the number of test images, the average is the
unweighted mean over the categories.

| Category | Images | Precision (baseline) | Precision (SwinCNN) | Recall (baseline) | Recall (SwinCNN) | F1 (baseline) | F1 (SwinCNN) |
|---|---|---|---|---|---|---|---|
| Flycatcher | 207 | 88.08 | 89.55 | 82.13 | 86.96 | 85.00 | 88.24 |
| Gull | 229 | 74.57 | 76.19 | 75.55 | 76.86 | 75.05 | 76.52 |
| Sparrow | 615 | 90.89 | 91.49 | 90.89 | 90.89 | 90.89 | 91.19 |
| Tern | 209 | 80.38 | 78.57 | 80.38 | 78.95 | 80.38 | 78.76 |
| Vireo | 199 | 93.94 | 94.44 | 93.47 | 93.97 | 93.70 | 94.21 |
| Warbler | 740 | 94.09 | 94.08 | 94.73 | 94.46 | 94.41 | 94.27 |
| Wren | 210 | 93.66 | 94.23 | 91.43 | 93.33 | 92.53 | 93.78 |
| **Average** | 344 | 87.94 | **88.36** | 86.94 | **87.92** | 87.42 | **88.14** |

### Visual interpretability

![Patch-wise feature maps and Grad-CAM](figures/patch_maps_gradcam.jpg)
*Input images, patch-wise maps and Grad-CAM on CUB-200-2011 (Fig. 5). Red boxes: cells where the patch-wise module
responds most strongly. Grad-CAM on all four datasets: [Where does it look?](#swincnn-in-plain-words) above (Fig. 6).*

## Conclusion and future work

Patch-wise learning guides the Swin Transformer toward discriminative local regions; with the fusion convolution it
gains 0.40 (Swin) and 0.70 (ViT) points on CUB-200-2011, and SwinCNN matches or exceeds the best previous result on
all four datasets.

Future work:

1. Run the missing ablation row and several seeds, with model selection on a validation split.
2. Fusion that interacts with the Swin features (the current head is linear in the evidence map), and padding in the
   head convolution, which ignores the last row and column of the 12 × 12 map.
3. Deploy the lightweight receptive field-wise CNN for real-time inference on resource-constrained devices.

## Acknowledgements

Backbones and pretrained weights: [timm](https://github.com/huggingface/pytorch-image-models). Datasets:
[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) (Wah et al., 2011),
[NA-Birds](https://dl.allaboutbirds.org/nabirds) (Van Horn et al., 2015),
[Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) (Khosla et al., 2011),
[Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (Nilsback and Zisserman, 2008).
Grad-CAM: Selvaraju et al., 2017.
