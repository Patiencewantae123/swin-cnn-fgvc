# SwinCNN simulator

An interactive, step-by-step explanation of **SwinCNN: Patch-wise CNN Guidance for Swin Transformer**, a model for
telling apart look-alike birds, dogs and flowers. The page runs in any browser. It explains each step of the model in
plain words for newcomers, and shows the exact tensor shapes, equations and code for researchers.

<p align="center"><img src="how_it_works.svg" width="860" alt="Animated walk-through of SwinCNN in seven steps"></p>

**Contents**

1. [In one minute](#in-one-minute)
2. [The problem we are solving](#the-problem-we-are-solving)
3. [Our approach and contributions](#our-approach-and-contributions)
4. [Using the simulator](#using-the-simulator)
5. [A guided tour in ten steps](#a-guided-tour-in-ten-steps)
6. [Reported results](#reported-results)
7. [Formal definition](#formal-definition)
8. [For researchers: what the fusion can and cannot do](#for-researchers-what-the-fusion-can-and-cannot-do)
9. [What the simulation computes exactly](#what-the-simulation-computes-exactly)
10. [Limitations](#limitations)
11. [Files and reproducibility](#files-and-reproducibility)
12. [References](#references)

---

## In one minute

- **The problem.** Many bird species, dog breeds and flowers look almost the same. A model must find the few small
  details that separate them, such as a head stripe or a wing bar.
- **Why it is hard.** Models trained only with image-level labels tend to rely on one small region and ignore other
  useful regions [1].
- **Our idea.** Make *every* region of the image accountable. A small CNN scores each patch of the image on its own,
  for every class. These per-patch scores form a "where to look" map that guides a strong global model, the Swin
  Transformer [2].
- **Result.** In the final presentation, SwinCNN reached 92.3% on CUB-200-2011, 93.2% on Stanford Dogs, 91.8% on
  NA-Birds and 99.6% on Oxford Flowers-102, above or equal to the best previous result in our comparison.
- **This folder.** A browser page that walks through the model on your own photo, with screenshots, equations and an
  optional connection to a trained checkpoint.

## The problem we are solving

**Fine-grained visual classification** (FGVC) is the recognition of sub-categories within one category: bird species,
dog breeds, flower species. It differs from ordinary image classification in two ways.

1. **Small differences between classes.** A Song Sparrow and a Savannah Sparrow, or a Brewer Blackbird and a Rusty
   Blackbird, differ in a few streaks, colours or proportions (left and middle columns below).
2. **Large differences within a class.** Pose, viewpoint, background and lighting change the whole image: the same
   Black-footed Albatross swimming and in flight (right column).

<p align="center"><img src="../figures/fine_grained_examples.jpg" width="480" alt="Look-alike pairs of bird species and one species in two poses"></p>

**Why standard models fall short.** A network trained with one label per image needs only *some* evidence to be right
on the training set. It tends to latch onto the single most discriminative region and to overlook other informative
regions [1]. This makes it fragile when that region is hidden or ambiguous. Vision Transformers such as Swin [2] model
the whole image at once, but nothing in their training asks each local region to carry class evidence of its own.

**Research question.** *Can we require every local region of the image to carry class evidence, and use that evidence
to guide a strong global backbone?*

## Our approach and contributions

**Intuition.** A birdwatcher combines two views: the overall shape and posture of the bird, and a check of small field
marks, one part at a time. SwinCNN does the same. A Swin Transformer provides the global view; a small patch-wise CNN
provides the part-by-part check; the two are fused before the decision.

| | Contribution | What it does | Code | Simulator step |
|---|---|---|---|---|
| **C1** | **Localized receptive field-wise learning** | A shallow CNN whose kernel size equals its stride (32 × 32 for Swin) gives one output cell per non-overlapping image patch, with one channel per class. Each cell is therefore a class score computed from *its own patch only*. Averaging the cells gives an auxiliary prediction trained with the image label (loss L<sub>P</sub>), which pushes every patch to carry class evidence. | `models/cnn.py` | 2, 3, 4 |
| **C2** | **Evidence-guided fusion** | The maps of the *k* = 50 most likely classes are averaged into one "where to look" map A<sub>cnn</sub>, added to every channel of the Swin feature map and mixed by a 3 × 3 convolution before the classifier. | `models/swin_cnn.py` | 5, 8, 9, 10 |
| **C3** | **Local–global alignment** | A loss L<sub>A</sub> pulls the patch evidence map and the Swin activation map toward each other, so the local and global branches agree on where the informative regions are. | `train.py` | 6, 7 |
| **C4** | **Evaluation on four benchmarks and two backbones** | CUB-200-2011, NA-Birds, Stanford Dogs and Oxford Flowers-102; ablations with Swin and ViT backbones; per-category analysis and Grad-CAM. | `train.py`, `evaluate.py`, `visualize.py` | Results tab |

The training objective combines the three losses: L = L<sub>C</sub> (final answer) + L<sub>P</sub> (patch-wise CNN's
own answer) + L<sub>A</sub> (alignment). This simulator is a fifth, practical contribution: it makes each of these
steps visible and inspectable.

## Using the simulator

| Mode | What runs | What you need |
|---|---|---|
| **Simulation** (default) | Every step of the model, with stand-in maps computed from the photo where trained weights would be needed ([details](#what-the-simulation-computes-exactly)) | A browser: open `simulation/index.html` |
| **Trained model** | The real checkpoint: predictions, patch-wise maps, backbone features, alignment loss and Grad-CAM | Python with PyTorch, a checkpoint from `train.py` |

```bash
# Simulation: open simulation/index.html in a browser, or serve it at http://127.0.0.1:8765/
python simulation/server.py

# Trained model (--data-root is only used to read class names)
python simulation/server.py --checkpoint runs/cub_swin_cnn/best_model.pth --data-root /path/to/data
```

The page always shows its mode: a banner, a badge in the header, and a *simulated values* or *trained model* tag on
each step.

**Controls.**

- **Photo:** one sample per dataset (a bird, a bird of prey, a dog, flowers), six look-alike CUB-200-2011 birds, or
  your own photo by drag and drop.
- **Steps:** the buttons, the arrow keys or *Play*. Hover over the photo to read the value of a cell.
- **Configuration:** dataset (number of classes), backbone (Swin-L, Swin-B, ViT-B/16), the two ablations of the
  presentation (patch-wise module, fusion convolution), padding of the head convolution, and *k*. With a trained model,
  the configuration is read from the checkpoint and locked.

<details>
<summary>URL parameters (open a given state, as used for the screenshots)</summary>

Example: `index.html?sample=dogs&step=5&theme=dark`

| Parameter | Values |
|---|---|
| `sample` | `cub`, `nabirds`, `dogs`, `flowers`, `brewer`, `rusty`, `song`, `savannah`, `albatross`, `albatross-flight` |
| `step` | 1 to 10 |
| `tab` | `pipeline`, `results`, `figures` |
| `theme` | `light`, `dark` |
| `dataset`, `backbone`, `k` | as in the configuration panel; `backbone` is `swin_l`, `swin_b` or `vit_b` |
| `pad`, `patch`, `conv`, `values` | `pad=1`, `patch=0`, `conv=0`, `values=1` |
| `hover`, `out` | `row,col` of a highlighted cell (stage) or head-convolution output |
| `connect` | `connect=0` skips connecting to the server |

</details>

## A guided tour in ten steps

| # | Step | In plain words | What to look for |
|---|---|---|---|
| 1 | Photo | The photo is stretched to 510 × 510 and the middle 384 × 384 is kept. | Solid square: test crop. Dashed: a training crop. |
| 2 | Squares | The photo is cut into a 12 × 12 grid of 32 × 32-pixel patches. | Hover a patch to zoom in. |
| 3 | Scores | The small CNN scores each patch for every class: one map per class. | Blue: evidence for the class, red: against. |
| 4 | CNN guess | Averaging each map gives the CNN's own answer, checked against the label (L<sub>P</sub>). | The *k* best classes are kept. |
| 5 | Where to look | The maps of the *k* most likely classes are averaged into one map. | Move the *k* slider: more maps, less noise. |
| 6 | Whole photo | The Swin Transformer describes every patch using the whole photo. | Its one-number summary per patch, A<sub>swin</sub>. |
| 7 | Agree | L<sub>A</sub> measures how much the two maps disagree. | Bright cells disagree most. |
| 8 | Combine | The "where to look" map is added to the Swin features. | mean(F) + A<sub>cnn</sub> on the photo. |
| 9 | Mix | A 3 × 3 convolution with stride 2 mixes neighbouring patches. | Hatched cells are never read (padding 0). |
| 10 | Decide | Pooling and a linear layer give one score per class. | With a trained model: top 5 and Grad-CAM. |

| | |
|---|---|
| ![Step 3 on a Song Sparrow](screenshots/01_patch_cnn_song_sparrow.png) | ![Step 5 on a dog](screenshots/02_where_to_look_dog.png) |
| **Step 3** on a Song Sparrow (CUB-200-2011): the six highest-scoring class maps, one shown on the photo. | **Step 5** on a dog (Stanford Dogs): the "where to look" map; cell opacity follows magnitude. |
| ![Step 7 on flowers, dark theme](screenshots/03_alignment_loss_flowers_dark.png) | ![Step 9 on a bird](screenshots/04_head_conv_coverage_bird.png) |
| **Step 7** on flowers (Oxford Flowers-102, dark theme): disagreement per cell and L<sub>A</sub> for this photo. | **Step 9** on a bird: how often the head convolution reads each cell; the last row and column are never read. |

All four screenshots are in simulation mode: the maps of steps 3, 5 and 7 are stand-ins, not outputs of the trained
model.

## Reported results

Top-1 accuracy (%) on the test split of each dataset, as reported in the final presentation.

| Dataset | Classes | Best previous result in our comparison | SwinCNN |
|---|---|---|---|
| CUB-200-2011 | 200 | 91.8 (CAP, IELT, MP-FGVC) | **92.3** |
| Stanford Dogs | 120 | 91.8 (IELT) | **93.2** |
| NA-Birds | 555 | 91.5 (FFVT) | **91.8** |
| Oxford Flowers-102 | 102 | 99.6 (IELT) | **99.6** |

On CUB-200-2011, the full model gains 0.40 points over the Swin backbone alone and 0.70 points over the ViT backbone
alone; adding the patch-wise map without the fusion convolution lowers accuracy on both (91.60 vs. 91.90 and 90.15 vs.
90.30). Per bird category, F1 improves for five of seven groups (Flycatcher +3.24, Gull +1.47, Wren +1.25, Vireo +0.51,
Sparrow +0.30) and drops for Tern (−1.62) and Warbler (−0.14). The *Reported results* tab of the simulator shows all
three analyses, each with a table view:

<p align="center"><img src="screenshots/05_reported_results.png" width="560" alt="Reported results tab of the simulator"></p>

See [Limitations](#limitations) for how these numbers were obtained.

## Formal definition

Notation: input $x \in \mathbb{R}^{3 \times 384 \times 384}$, $K$ classes, backbone $f_\theta$ with $C$ channels on a
$G \times G$ grid ($C = 1536$, $G = 12$ for Swin-L), patch size $P = 384 / G$, and $k = 50$.

$$F = f_\theta(x) \in \mathbb{R}^{C \times G \times G}, \qquad
M = W_2 * \mathrm{ReLU}\left(W_1 \ast_{P} x + b_1\right) + b_2 \in \mathbb{R}^{K \times G \times G}$$

where $\ast_P$ is a convolution with a $P \times P$ kernel and stride $P$, and $W_2$ is a $1 \times 1$ convolution.

$$z^{\mathrm{cnn}}_c = \frac{1}{G^2} \sum_{i,j} M_{c,i,j}, \qquad
S = \operatorname{top}_k\!\left(z^{\mathrm{cnn}}\right), \qquad
A^{\mathrm{cnn}}_{i,j} = \tanh\!\Big(\frac{1}{k} \sum_{c \in S} M_{c,i,j}\Big), \qquad
A^{\mathrm{swin}}_{i,j} = \tanh\!\Big(\frac{1}{C} \sum_{c=1}^{C} F_{c,i,j}\Big)$$

$$\tilde F_{c,i,j} = F_{c,i,j} + A^{\mathrm{cnn}}_{i,j}, \qquad
H = \mathrm{Conv}_{3 \times 3,\ \mathrm{stride}\ 2,\ \mathrm{pad}\ 0}(\tilde F) \in \mathbb{R}^{C \times O \times O},
\quad O = \left\lfloor \tfrac{G - 3}{2} \right\rfloor + 1, \qquad
z = W_{\mathrm{fc}}\, \mathrm{GAP}(H) + b_{\mathrm{fc}}$$

$$\mathcal{L} = \underbrace{\mathrm{CE}(z, y)}_{L_C} + \underbrace{\mathrm{CE}(z^{\mathrm{cnn}}, y)}_{L_P}
+ \underbrace{\frac{1}{G^2} \sum_{i,j} \left(A^{\mathrm{cnn}}_{i,j} - A^{\mathrm{swin}}_{i,j}\right)^2}_{L_A}$$

Grad-CAM [4], used in step 10 and by `visualize.py`, weights the backbone channels by their pooled gradients for the
predicted class $\hat y$:

$$\alpha_c = \frac{1}{G^2} \sum_{i,j} \frac{\partial z_{\hat y}}{\partial F_{c,i,j}}, \qquad
\mathrm{CAM}_{i,j} = \mathrm{ReLU}\Big(\sum_c \alpha_c F_{c,i,j}\Big)$$

| # | Quantity | Code |
|---|---|---|
| 1–2 | preprocessing, $G$, $P$ | `datasets/common.py` (`build_transform`), `models/cnn.py` (`conv1`) |
| 3–5 | $M$, $z^{\mathrm{cnn}}$, $S$, $A^{\mathrm{cnn}}$ | `models/cnn.py`, `models/swin_cnn.py` (`forward`) |
| 6 | $F$, $A^{\mathrm{swin}}$ | `models/swin.py`, `models/vit.py` |
| 4, 7, 10 | $L_P$, $L_A$, $L_C$ | `train.py` (`compute_loss`) |
| 8–10 | $\tilde F$, $H$, $z$, Grad-CAM | `models/swin_cnn.py` (`out_conv`, `classifier`), `visualize.py` (`grad_cam`) |

## For researchers: what the fusion can and cannot do

The following properties follow directly from the definition above and from the code. They are not claims of the
presentation, and they hold for any trained weights.

**Property 1: the patch-wise map shifts the class scores additively.** No nonlinearity follows the addition: the head
convolution, the pooling and the classifier are all affine. With $K_{\mathrm{conv}}$ the convolution weights,
$\kappa_{c,u,v} = \sum_{c'} (K_{\mathrm{conv}})_{c,c',u,v}$ and $\mathbb{1}$ the all-ones vector over channels,

$$z(F, A^{\mathrm{cnn}}) = \underbrace{z(F, 0)}_{\text{backbone only}} + \; Q \,\mathrm{vec}(A^{\mathrm{cnn}}), \qquad
Q = W_{\mathrm{fc}}\, \kappa\, T \in \mathbb{R}^{K \times G^2}$$

where $T \in \mathbb{R}^{9 \times G^2}$ records which window offset reads which cell, $T_{(u,v),(p,q)} =
\tfrac{1}{O^2}\,\big|\{(i,j) : 2i + u = p,\ 2j + v = q\}\big|$. $Q$ does not depend on the image. The patch branch
therefore changes the logits by an amount that depends on $A^{\mathrm{cnn}}$ alone, never on its interaction with the
Swin features $F$. Local and global information interact only during training, through $L_A$ and the shared
gradients.

**Property 2: the shift lives in a low-dimensional subspace.** Since $\kappa \in \mathbb{R}^{C \times 9}$,
$\operatorname{rank} Q \le 9$: whatever the image, the patch branch moves the $K$ class scores within a fixed subspace of
at most 9 dimensions. Without the fusion convolution (the "+ patch module, addition" row of the ablation),
$Q = \tfrac{1}{G^2}\, W_{\mathrm{fc}} \mathbb{1}\, \mathbb{1}^\top$ has rank 1: every image's map moves all class scores
along the same fixed direction $W_{\mathrm{fc}}\mathbb{1}$, scaled by the mean of $A^{\mathrm{cnn}}$, which cannot favour
one class over another in an image-specific way. This is consistent with that row scoring below the backbone alone on
both backbones.

**Property 3: one row and one column carry no weight.** For even $G$, the columns of $T$, and hence of $Q$, are zero for
the cells in row $G-1$ and column $G-1$: 23 of 144 cells for Swin, 47 of 576 for ViT-B/16 (step 9 of the simulator).
Evidence found there by the patch-wise CNN cannot reach the final prediction.

**What this means.** The fusion convolution is what turns the patch-wise map into class-specific evidence, but it also
acts on the backbone features $F$ and adds 21.2M parameters. The ablation has no row with the convolution but without
the patch-wise module, so the 0.40-point gain cannot be split between the two. Natural extensions are a fusion that
interacts with $F$ (for example a multiplicative gate $F \odot \sigma(A^{\mathrm{cnn}})$, or a nonlinearity after the
convolution), padding 1 in the head convolution, and the missing ablation row.

## What the simulation computes exactly

**Exact in both modes:** the preprocessing geometry, the grid and patch sizes of each backbone, every tensor shape, the
top-k selection, the averaging and tanh, the alignment loss, the channel mean after fusion, and the read count of every
cell under the head convolution for padding 0 and 1. The page computes these from the definitions above.

**Approximated in simulation mode:** the class maps $M$ and the channel mean of $F$, which need trained weights. The page
replaces them with stand-ins computed from the photo, with a fixed random seed (20261217):

- a per-patch saliency $s_p \in [0, 1]$: the min-max normalized mix $0.55\,\hat c_p + 0.30\,\hat e_p + 0.15\,g_p$ of
  the colour distance of patch $p$ to the mean colour of the border patches ($c$), its mean absolute luminance
  gradient ($e$) and a Gaussian centre prior ($g$), where hats denote min-max normalization;
- class maps $\hat M_{c,p} = 0.8\,a_c\,\bar s_p + b_c + 2\,g_c \langle \mu_p - \bar\mu, u_c \rangle + 0.35\,\varepsilon_{c,p}$,
  with $\bar s$ the z-scored saliency, $\mu_p$ the mean colour of patch $p$, random class parameters
  $a_c \sim U(0.4, 1)$, $b_c \sim N(0, 0.3^2)$, $g_c \sim U(0, 0.8)$, a random unit colour direction $u_c$ and
  $\varepsilon \sim N(0, 1)$;
- a backbone channel mean $0.8\,\mathrm{box}_{3 \times 3}(\bar s)_p - 0.1 + 0.15\,\varepsilon'_p$, a smoothed saliency.

The stand-ins make the mechanics visible (for example, the noise of $A^{\mathrm{cnn}}$ falls roughly as $1/\sqrt{k}$)
but carry no learned information. The simulation therefore never shows class names or a prediction: step 4 ranks
anonymous classes and step 10 asks for the trained model.

**Trained-model mode** replaces $M$ (for the five top classes of the auxiliary head), $A^{\mathrm{cnn}}$, the channel
mean of $F$, $L_A$, the predictions and Grad-CAM with the checkpoint's outputs for the photo.

## Limitations

- **How the reported numbers were obtained.** They come from the final presentation and were produced by the original
  training code. That code picked the checkpoint with the best *test* accuracy, which biases the numbers upward, and it
  had training bugs (gradient accumulation, learning-rate schedule, auxiliary loss) that were fixed later. Each number
  is a single run; no variance over seeds was reported. A rerun of the current code will not reproduce them exactly.
- **Margins.** The gains over the best previous result range from 0.0 (Oxford Flowers-102, a tie) to 1.4 points
  (Stanford Dogs). Without several seeds or confidence intervals, differences of a few tenths of a point may be within
  run-to-run variation.
- **The fusion.** See [Properties 1–3](#for-researchers-what-the-fusion-can-and-cannot-do).
- **Grad-CAM** is one of several attribution methods and is computed on the backbone feature map; its heat maps are
  qualitative evidence of where the model looks, not proof of why it decides.
- **Simulation mode** uses stand-ins, as described above; only the trained-model mode shows what the model has learned.

## Files and reproducibility

| File | Purpose |
|---|---|
| `index.html` | The simulator: one self-contained page, no external libraries or network access |
| `samples.js` | Sample photos embedded as data URLs, so the page can read their pixels when opened from disk (generated) |
| `how_it_works.svg` | Animated plain-language walk-through, also shown in the main README (generated) |
| `build_assets.js` | Regenerates `samples.js` and `how_it_works.svg` from `figures/`: `node simulation/build_assets.js` |
| `server.py` | Serves the page and, with `--checkpoint`, runs the trained model (`/api/info`, `/api/predict`; see its docstring) |
| `screenshots/` | The screenshots in this README |

The screenshots were taken with headless Microsoft Edge (Chrome works the same way) through the URL parameters, for
example:

```bash
msedge --headless=new --hide-scrollbars --window-size=1500,1215 --virtual-time-budget=10000 \
  --screenshot=02_where_to_look_dog.png "file:///.../simulation/index.html?sample=dogs&step=5&connect=0"
```

Images: Fig. 3 (look-alike birds), Fig. 5 (patch-wise map and Grad-CAM of the trained model) and Fig. 7 (one photo per
dataset) of the final presentation; the photos come from the datasets cited below.

## References

1. K. K. Singh and Y. J. Lee. Hide-and-Seek: Forcing a network to be meticulous for weakly-supervised object and action
   localization. *ICCV*, 2017.
2. Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin and B. Guo. Swin Transformer: Hierarchical vision
   transformer using shifted windows. *ICCV*, 2021.
3. A. Dosovitskiy et al. An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*, 2021.
4. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra. Grad-CAM: Visual explanations from deep
   networks via gradient-based localization. *ICCV*, 2017.
5. C. Wah, S. Branson, P. Welinder, P. Perona and S. Belongie. The Caltech-UCSD Birds-200-2011 dataset. Technical
   Report CNS-TR-2011-001, California Institute of Technology, 2011.
6. G. Van Horn et al. Building a bird recognition app and large scale dataset with citizen scientists: The fine print
   in fine-grained dataset collection. *CVPR*, 2015.
7. A. Khosla, N. Jayadevaprakash, B. Yao and L. Fei-Fei. Novel dataset for fine-grained image categorization: Stanford
   Dogs. *CVPR Workshop on Fine-Grained Visual Categorization*, 2011.
8. M.-E. Nilsback and A. Zisserman. Automated flower classification over a large number of classes. *ICVGIP*, 2008.
9. R. Wightman. PyTorch Image Models (timm). https://github.com/huggingface/pytorch-image-models, 2019.
