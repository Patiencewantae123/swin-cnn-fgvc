# SwinCNN simulator

Interactive, step-by-step explanation of **SwinCNN: Patch-wise CNN Guidance for Swin Transformer** for fine-grained
classification of birds, dogs and flowers. Plain words for newcomers; tensor shapes, equations and code for
researchers. Runs in any browser.

<p align="center"><img src="how_it_works.png" width="860" alt="Animated walk-through of SwinCNN in seven steps"></p>

**Contents:** [Summary](#summary) · [Problem](#problem) · [Contributions](#contributions) ·
[Usage](#usage) · [Guided tour](#guided-tour) · [Results](#results) · [Formal definition](#formal-definition) ·
[Analysis of the fusion](#analysis-of-the-fusion) · [Simulation vs. trained model](#simulation-vs-trained-model) ·
[Limitations](#limitations) · [Files](#files) · [References](#references)

## Summary

- **Problem:** look-alike classes (bird species, dog breeds, flowers) differ only in small local details.
- **Difficulty:** models trained with image-level labels rely on one small region and ignore other informative ones [1].
- **Idea:** a small CNN scores every image patch for every class; the resulting "where to look" map guides a Swin
  Transformer [2].
- **Reported results:** 92.3% CUB-200-2011, 93.2% Stanford Dogs, 91.8% NA-Birds, 99.6% Oxford Flowers-102; above or
  equal to the best previous result in our comparison.
- **This folder:** a browser page that runs the model step by step on any photo, with an optional trained checkpoint.

## Problem

Fine-grained visual classification (FGVC) distinguishes sub-categories of one category. Two properties make it hard:

1. **Small inter-class differences:** Song vs. Savannah Sparrow, Brewer vs. Rusty Blackbird (left, middle).
2. **Large intra-class variation:** pose, viewpoint and background, e.g. one Black-footed Albatross swimming and flying
   (right).

<p align="center"><img src="../figures/fine_grained_examples.jpg" width="480" alt="Look-alike bird species and one species in two poses"></p>

With image-level labels, a network needs only *some* evidence to fit the training set, so it latches onto the most
discriminative region and overlooks others [1]. Transformers such as Swin [2] model the whole image, but no training
signal requires each region to carry class evidence.

**Research question:** can every local region be made to carry class evidence, and can that evidence guide a strong
global backbone?

## Contributions

Intuition: like a birdwatcher, combine the global view (Swin Transformer) with a part-by-part check (patch-wise CNN).

| | Contribution | Mechanism | Code | Step |
|---|---|---|---|---|
| **C1** | Localized receptive field-wise learning | CNN with kernel = stride = 32: one output cell per non-overlapping patch, one channel per class. Pooled cells form an auxiliary prediction trained on the label (L<sub>P</sub>), so each patch must carry class evidence. | `models/cnn.py` | 2–4 |
| **C2** | Evidence-guided fusion | Maps of the top *k* = 50 classes averaged into A<sub>cnn</sub>, added to every Swin channel, mixed by a 3 × 3 convolution. | `models/swin_cnn.py` | 5, 8–10 |
| **C3** | Local–global alignment | L<sub>A</sub> pulls the patch evidence map and the Swin activation map together. | `train.py` | 6, 7 |
| **C4** | Evaluation | Four benchmarks, Swin and ViT ablations, per-category analysis, Grad-CAM. | `train.py`, `evaluate.py`, `visualize.py` | Results tab |

Objective: L = L<sub>C</sub> (main head) + L<sub>P</sub> (patch-wise head) + L<sub>A</sub> (alignment).

## Usage

| Mode | Runs | Needs |
|---|---|---|
| **Simulation** (default) | All steps; stand-in maps where trained weights are needed ([details](#simulation-vs-trained-model)) | A browser: open `index.html` |
| **Trained model** | Real predictions, patch-wise maps, backbone features, L<sub>A</sub>, Grad-CAM | PyTorch and a checkpoint from `train.py` |

### Launch the frontend

First get the repository (GitHub shows `index.html` as source code, not as a page):

```bash
git clone https://github.com/Patiencewantae123/swin-cnn-fgvc.git
cd swin-cnn-fgvc
git checkout simulation            # the branch with the simulator, until it is merged
```

**Option A: open the file (no installation).** Double-click `simulation/index.html`, or:

```bash
start simulation\index.html        # Windows
open simulation/index.html         # macOS
xdg-open simulation/index.html     # Linux
```

**Option B: local server (Python 3 only, no packages).**

```bash
python simulation/server.py        # then open http://127.0.0.1:8765/
```

**Option C: with a trained model** (needs `pip install -r requirements.txt` and a checkpoint from `train.py`):

```bash
python simulation/server.py --checkpoint runs/cub_swin_cnn/best_model.pth --data-root /path/to/data
```

Open http://127.0.0.1:8765/; the page connects automatically and the badge changes to *Trained model*. If the page
was opened from disk (option A), enter `http://127.0.0.1:8765` under *3. Trained model* and click *Connect*.
`--data-root` is read only for class names; without it, classes are shown as numbers. Stop the server with Ctrl+C.

| Problem | Fix |
|---|---|
| `python` not found, or opens the Microsoft Store (Windows) | Use the launcher: `py simulation/server.py` |
| Port 8765 already in use | `python simulation/server.py --port 9000`, open http://127.0.0.1:9000/ |
| "Could not reach …" under *Trained model* | The server is not running, or the address or port differs |
| "Server has no checkpoint" | Restart the server with `--checkpoint` |
| Classes shown as `class 17` | Add `--data-root` pointing to the dataset folder |
| No sample photos | `samples.js` is missing: run `node simulation/build_assets.js`, or drop your own photo |

A banner, a header badge and a tag on each step show the current mode.

- **Photo:** one sample per dataset, six look-alike CUB birds, or your own (drag and drop).
- **Navigation:** buttons, arrow keys or *Play*; hover the photo for cell values.
- **Configuration:** dataset (number of classes), backbone (Swin-L, Swin-B, ViT-B/16), ablations (patch-wise module,
  fusion convolution), head-convolution padding, *k*. Locked to the checkpoint in trained-model mode.

<details>
<summary>URL parameters</summary>

Example: `index.html?sample=dogs&step=5&theme=dark`

| Parameter | Values |
|---|---|
| `sample` | `cub`, `nabirds`, `dogs`, `flowers`, `brewer`, `rusty`, `song`, `savannah`, `albatross`, `albatross-flight` |
| `step` | 1–10 |
| `tab` | `pipeline`, `results`, `figures` |
| `theme` | `light`, `dark` |
| `dataset`, `backbone`, `k` | as in the panel; `backbone`: `swin_l`, `swin_b`, `vit_b` |
| `pad=1`, `patch=0`, `conv=0`, `values=1` | padding 1, no patch module, no fusion convolution, values in cells |
| `hover`, `out` | `row,col` of a highlighted input cell or head-convolution output |
| `connect=0` | do not connect to the server |

</details>

## Guided tour

| # | Step | What happens | Look for |
|---|---|---|---|
| 1 | Photo | Resize to 510 × 510, crop 384 × 384 | Solid: test crop; dashed: a training crop |
| 2 | Squares | 12 × 12 grid of 32 × 32 patches | Hover to zoom a patch |
| 3 | Scores | Patch CNN: one score map per class | Blue: evidence for, red: against |
| 4 | CNN guess | Average of each map → auxiliary prediction (L<sub>P</sub>) | Top *k* classes kept |
| 5 | Where to look | Mean of the top-*k* maps, tanh → A<sub>cnn</sub> | Larger *k*, less noise |
| 6 | Whole photo | Swin features F; A<sub>swin</sub> = tanh(channel mean) | Global activation per patch |
| 7 | Agree | L<sub>A</sub> = mean squared difference of the two maps | Bright cells disagree most |
| 8 | Combine | F + A<sub>cnn</sub> on every channel | mean(F) + A<sub>cnn</sub> |
| 9 | Mix | 3 × 3 convolution, stride 2 | Hatched cells are never read |
| 10 | Decide | Pooling, linear layer → class scores | Top 5 and Grad-CAM (trained model) |

| | |
|---|---|
| ![Step 3 on a Song Sparrow](screenshots/01_patch_cnn_song_sparrow.png) | ![Step 5 on a dog](screenshots/02_where_to_look_dog.png) |
| **Step 3**, Song Sparrow: top six class maps, one on the photo. | **Step 5**, dog: A<sub>cnn</sub>; opacity follows magnitude. |
| ![Step 7 on flowers, dark theme](screenshots/03_alignment_loss_flowers_dark.png) | ![Step 9 on a bird](screenshots/04_head_conv_coverage_bird.png) |
| **Step 7**, flowers (dark theme): per-cell disagreement and L<sub>A</sub>. | **Step 9**, bird: read count per cell; last row and column unread. |

Screenshots are in simulation mode: maps in steps 3, 5 and 7 are stand-ins.

## Results

Top-1 accuracy (%), test split, as reported in the final presentation.

| Dataset | Classes | Best previous (method) | SwinCNN |
|---|---|---|---|
| CUB-200-2011 | 200 | 91.8 (CAP, IELT, MP-FGVC) | **92.3** |
| Stanford Dogs | 120 | 91.8 (IELT) | **93.2** |
| NA-Birds | 555 | 91.5 (FFVT) | **91.8** |
| Oxford Flowers-102 | 102 | 99.6 (IELT) | **99.6** |

- **Ablation (CUB):** full model +0.40 over Swin alone, +0.70 over ViT alone; patch map without the fusion convolution
  is below the backbone alone (91.60 vs. 91.90, 90.15 vs. 90.30).
- **Per category (CUB, F1):** Flycatcher +3.24, Gull +1.47, Wren +1.25, Vireo +0.51, Sparrow +0.30, Warbler −0.14,
  Tern −1.62.

<p align="center"><img src="screenshots/05_reported_results.png" width="560" alt="Reported results tab"></p>

See [Limitations](#limitations) for how these numbers were obtained.

## Formal definition

Input $x \in \mathbb{R}^{3 \times 384 \times 384}$, $K$ classes, backbone $f_\theta$ with $C$ channels on a $G \times G$
grid ($C = 1536$, $G = 12$ for Swin-L), patch size $P = 384 / G$, $k = 50$.

$$F = f_\theta(x) \in \mathbb{R}^{C \times G \times G}, \qquad
M = W_2 * \mathrm{ReLU}\left(W_1 \ast_{P} x + b_1\right) + b_2 \in \mathbb{R}^{K \times G \times G}$$

$\ast_P$: convolution with a $P \times P$ kernel and stride $P$; $W_2$: $1 \times 1$ convolution.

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

Grad-CAM [4] for the predicted class $\hat y$ (step 10, `visualize.py`):

$$\alpha_c = \frac{1}{G^2} \sum_{i,j} \frac{\partial z_{\hat y}}{\partial F_{c,i,j}}, \qquad
\mathrm{CAM}_{i,j} = \mathrm{ReLU}\Big(\sum_c \alpha_c F_{c,i,j}\Big)$$

| Step | Quantity | Code |
|---|---|---|
| 1–2 | preprocessing, $G$, $P$ | `datasets/common.py` (`build_transform`), `models/cnn.py` (`conv1`) |
| 3–5 | $M$, $z^{\mathrm{cnn}}$, $S$, $A^{\mathrm{cnn}}$ | `models/cnn.py`, `models/swin_cnn.py` (`forward`) |
| 6 | $F$, $A^{\mathrm{swin}}$ | `models/swin.py`, `models/vit.py` |
| 4, 7, 10 | $L_P$, $L_A$, $L_C$ | `train.py` (`compute_loss`) |
| 8–10 | $\tilde F$, $H$, $z$, Grad-CAM | `models/swin_cnn.py` (`out_conv`, `classifier`), `visualize.py` (`grad_cam`) |

## Analysis of the fusion

Our analysis of the code, not a claim of the presentation. It holds for any trained weights.

**Property 1: the patch map shifts the logits additively.** Convolution, pooling and classifier after the addition are
all affine. With $\kappa_{c,u,v} = \sum_{c'} (K_{\mathrm{conv}})_{c,c',u,v}$ (convolution weights summed over input
channels):

$$z(F, A^{\mathrm{cnn}}) = \underbrace{z(F, 0)}_{\text{backbone only}} + \; Q \,\mathrm{vec}(A^{\mathrm{cnn}}), \qquad
Q = W_{\mathrm{fc}}\, \kappa\, T \in \mathbb{R}^{K \times G^2}$$

$T \in \mathbb{R}^{9 \times G^2}$ maps window offsets to cells: $T_{(u,v),(p,q)} =
\tfrac{1}{O^2}\,\big|\{(i,j) : 2i + u = p,\ 2j + v = q\}\big|$. $Q$ is image-independent, so the patch branch never
interacts with $F$ in the forward pass; the branches interact only in training, through $L_A$ and shared gradients.

**Property 2: the shift has rank at most 9.** $\kappa \in \mathbb{R}^{C \times 9}$, so $\operatorname{rank} Q \le 9$.
Without the fusion convolution, $Q = \tfrac{1}{G^2} W_{\mathrm{fc}} \mathbb{1} \mathbb{1}^\top$ has rank 1: every image
shifts all logits along the fixed direction $W_{\mathrm{fc}}\mathbb{1}$, scaled by the mean of $A^{\mathrm{cnn}}$. This
cannot favour classes per image, consistent with that ablation row scoring below the backbone alone.

**Property 3: one row and column carry no weight.** For even $G$, columns of $Q$ for row $G-1$ and column $G-1$ are
zero: 23 of 144 cells (Swin), 47 of 576 (ViT-B/16). Evidence there cannot reach the prediction (step 9).

**Implications.** The fusion convolution makes the patch map class-specific, but it also acts on $F$ and adds 21.2M
parameters; with no ablation row "convolution without patch module", the +0.40 cannot be attributed to the patch branch
alone. Extensions: fusion that interacts with $F$ (e.g. gating $F \odot \sigma(A^{\mathrm{cnn}})$, a nonlinearity after
the convolution), padding 1, and the missing ablation row.

## Simulation vs. trained model

**Exact in both modes:** preprocessing geometry, grid and patch sizes, tensor shapes, top-k selection, averaging and
tanh, $L_A$, channel mean after fusion, read counts of the head convolution (padding 0 and 1).

**Stand-ins in simulation mode** (for $M$ and the channel mean of $F$; seed 20261217):

- saliency $s_p \in [0, 1]$: min-max normalized $0.55\,\hat c_p + 0.30\,\hat e_p + 0.15\,g_p$, with $c$ the colour
  distance of patch $p$ to the border-patch mean colour, $e$ its mean absolute luminance gradient, $g$ a Gaussian
  centre prior, hats: min-max normalization;
- class maps $\hat M_{c,p} = 0.8\,a_c\,\bar s_p + b_c + 2\,g_c \langle \mu_p - \bar\mu, u_c \rangle + 0.35\,\varepsilon_{c,p}$;
  $\bar s$: z-scored saliency, $\mu_p$: mean patch colour, $a_c \sim U(0.4, 1)$, $b_c \sim N(0, 0.3^2)$,
  $g_c \sim U(0, 0.8)$, $u_c$: random unit colour direction, $\varepsilon \sim N(0, 1)$;
- backbone channel mean: $0.8\,\mathrm{box}_{3 \times 3}(\bar s)_p - 0.1 + 0.15\,\varepsilon'_p$.

Stand-ins show the mechanics (e.g. noise of $A^{\mathrm{cnn}}$ falls as $\approx 1/\sqrt{k}$) but contain no learned
information, so the simulation shows no class names or predictions.

**Trained-model mode** uses the checkpoint's $M$ (top five classes of the auxiliary head), $A^{\mathrm{cnn}}$, channel
mean of $F$, $L_A$, predictions and Grad-CAM.

## Limitations

- **Reported numbers:** from the presentation, produced by the original code, which selected the checkpoint by *test*
  accuracy (upward bias) and had training bugs fixed later (gradient accumulation, learning-rate schedule, auxiliary
  loss). Single runs, no seed variance; a rerun of the current code will differ.
- **Margins:** 0.0 (Flowers, tie) to 1.4 points (Dogs). Without seeds or confidence intervals, gains of a few tenths
  may be within run-to-run variation.
- **Fusion:** see [Analysis of the fusion](#analysis-of-the-fusion).
- **Grad-CAM:** one attribution method, on the backbone map; qualitative, not causal.
- **Simulation mode:** stand-ins; only trained-model mode shows learned behaviour.

## Files

| File | Purpose |
|---|---|
| `index.html` | Simulator; self-contained, no external libraries or network |
| `samples.js` | Sample photos as data URLs, readable when opened from disk (generated) |
| `how_it_works.png` | Animated walk-through (animated PNG) shown in both READMEs (generated) |
| `how_it_works.svg` | Source of the animation, animated vector version for browsers (generated) |
| `build_assets.js` | Regenerates `samples.js` and `how_it_works.svg`: `node simulation/build_assets.js` |
| `render_animation.js` | Renders the SVG with headless Chrome or Edge into `how_it_works.png`: `node simulation/render_animation.js` |
| `server.py` | Serves the page; with `--checkpoint`, runs the model (`/api/info`, `/api/predict`) |
| `screenshots/` | Screenshots above |

Screenshots: headless Edge or Chrome with URL parameters, e.g.

```bash
msedge --headless=new --hide-scrollbars --window-size=1500,1215 --virtual-time-budget=10000 \
  --screenshot=02_where_to_look_dog.png "file:///.../simulation/index.html?sample=dogs&step=5&connect=0"
```

Images: Figs. 3, 5 and 7 of the final presentation; photos from the datasets below.

## References

1. K. K. Singh, Y. J. Lee. Hide-and-Seek: Forcing a network to be meticulous for weakly-supervised object and action
   localization. *ICCV*, 2017.
2. Z. Liu et al. Swin Transformer: Hierarchical vision transformer using shifted windows. *ICCV*, 2021.
3. A. Dosovitskiy et al. An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*, 2021.
4. R. R. Selvaraju et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*,
   2017.
5. C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. The Caltech-UCSD Birds-200-2011 dataset. Tech. Rep.
   CNS-TR-2011-001, Caltech, 2011.
6. G. Van Horn et al. Building a bird recognition app and large scale dataset with citizen scientists. *CVPR*, 2015.
7. A. Khosla, N. Jayadevaprakash, B. Yao, L. Fei-Fei. Novel dataset for fine-grained image categorization: Stanford
   Dogs. *CVPR Workshop on FGVC*, 2011.
8. M.-E. Nilsback, A. Zisserman. Automated flower classification over a large number of classes. *ICVGIP*, 2008.
9. R. Wightman. PyTorch Image Models (timm). https://github.com/huggingface/pytorch-image-models, 2019.
