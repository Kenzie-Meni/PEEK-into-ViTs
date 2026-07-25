# PEEK and RVC for Vision Transformers

This repository is a research sandbox for extending PEEK variance and Relative
Variance Contribution (RVC) from convolutional feature maps to Vision
Transformers (ViTs). It records the mathematical choices, completed experiments,
current results, limitations, and useful next experiments.

The central question is not only whether PEEK can be computed on ViT tensors—it
can—but **which internal ViT representation is the most meaningful analogue of
a nonlinear CNN feature map**.

## Current conclusions

- PEEK and RVC are well-defined on spatial patch-token representations after
  excluding the class token.
- Post-block residual tokens, attention-branch outputs, and post-GELU MLP
  features produce substantially different RVC profiles.
- The MLP-GELU representation is the cleanest analogue of nonlinear CNN
  channels and gave the best average precision in the single-branch
  mistake-detection experiment.
- Attention-output PEEK appears qualitatively finer and more fragmented, while
  MLP-GELU PEEK often covers broader regions. This observation has not yet been
  quantified.
- Attention and MLP RVC are complementary. Retaining both 12-block profiles
  produced the strongest exploratory mistake-detection result.
- These results support feasibility on ViTs, but they do not yet establish
  generality, causal importance, or explanation faithfulness.

## Model and data

All completed experiments used:

- Model: Torchvision ViT-B/16 with ImageNet-1k V1 pretrained weights.
- Input resolution: $224\times224$.
- Patch size: $16\times16$.
- Patch-token grid: $14\times14$, giving $N=196$ spatial tokens.
- Transformer blocks: $L=12$.
- Residual/attention dimension: $D=768$.
- Expanded MLP dimension: $D_{\mathrm{MLP}}=3072$.
- Dataset: the complete Imagenette validation split, $n=3925$.
- Mistakes: 593.
- Top-1 accuracy: 0.8489.

The code maps Imagenette WordNet directory names to their correct ImageNet-1k
output indices. The local `ImageFolder` labels from 0 to 9 are **not** valid
ImageNet logit indices.

## Transformer block notation

Let

```math
X^{(\ell-1)}\in\mathbb{R}^{(N+1)\times D}
```

be the input to block $\ell$, including the class token. In a pre-normalized
ViT block, the two residual updates can be written schematically as

```math
U^{(\ell)}
=
X^{(\ell-1)}
+
\operatorname{Attn}\!\left(
  \operatorname{LN}_1(X^{(\ell-1)})
\right),
```

```math
X^{(\ell)}
=
U^{(\ell)}
+
\operatorname{MLP}\!\left(
  \operatorname{LN}_2(U^{(\ell)})
\right).
```

For PEEK, the class token is removed. The remaining $N=196$ patch tokens are
ordered on their natural $H_p\times W_p=14\times14$ grid.

## Shared PEEK formulation

For any selected block representation

```math
A^{(\ell)}\in\mathbb{R}^{N\times D_r},
```

where $D_r$ depends on the representation, each feature dimension is shifted
over spatial token positions:

```math
a^{+(\ell)}_{n,d}
=
a^{(\ell)}_{n,d}
-
\min_{n'}a^{(\ell)}_{n',d}
+
\epsilon.
```

The implementation uses $\epsilon=10^{-6}$. This matches the CNN formulation:
each embedding or hidden dimension is treated like one feature channel, and its
relative spatial differences are preserved.

The PEEK value for patch token $n$ is

```math
p^{(\ell)}_n
=
\sum_{d=1}^{D_r}
g\!\left(a^{+(\ell)}_{n,d}\right),
\qquad
g(x)=-x\log x.
```

Reshaping

```math
\{p^{(\ell)}_n\}_{n=1}^{196}
\longrightarrow
P^{(\ell)}\in\mathbb{R}^{14\times14}
```

produces the spatial PEEK map.

PEEK is entropy-inspired; it is not a normalized Shannon entropy. The shifted
activations do not form a probability distribution.

### PEEK variance

The spatial PEEK variance for block $\ell$ is

```math
\sigma_\ell^2
=
\frac{1}{N}
\sum_{n=1}^{N}
\left(p^{(\ell)}_n-\bar p^{(\ell)}\right)^2,
\qquad
\bar p^{(\ell)}
=
\frac{1}{N}\sum_{n=1}^{N}p^{(\ell)}_n.
```

The implementation uses the population variance (`unbiased=False`).

### Relative Variance Contribution

For each image, block-wise RVC is

```math
\operatorname{RVC}_\ell
=
\frac{\sigma_\ell^2}
{\sum_{k=1}^{L}\sigma_k^2}.
```

Consequently,

```math
\sum_{\ell=1}^{L}\operatorname{RVC}_\ell=1.
```

The reported mean RVC curves average these per-image normalized profiles.

## Representation variants

The same PEEK functional is applied to three different tensors. This does not
make the tensors semantically identical; it provides matched measurements of
different computations within a transformer block.

### 1. Post-block residual tokens

Command-line name: `residual`

```math
A_{\mathrm{res}}^{(\ell)}
=
X^{(\ell)}_{\mathrm{patch}}
\in\mathbb{R}^{196\times768}.
```

This is the most direct interpretation of "token representations output by a
ViT block." It describes the complete post-block representation, but combines
the identity path, attention update, and MLP update. That mixture can make its
spatial maps difficult to interpret.

### 2. Attention-branch output

Command-line name: `attention`

```math
A_{\mathrm{attn}}^{(\ell)}
=
\operatorname{Attn}\!\left(
  \operatorname{LN}_1(X^{(\ell-1)})
\right)_{\mathrm{patch}}
\in\mathbb{R}^{196\times768}.
```

This is the value-weighted, concatenated, output-projected attention result
before residual addition. It is **not** the raw token-to-token attention matrix
and it is not a per-head attention visualization.

Attention-output PEEK measures the spatial heterogeneity of contextually mixed
token features. Qualitatively, these maps often appear fine-grained or
fragmented, but that observation still needs a dataset-level spatial-scale test.

### 3. Post-GELU MLP hidden features

Command-line name: `mlp-gelu`

If the block MLP is

```math
\operatorname{MLP}(z)
=
W_2\,\operatorname{GELU}(W_1z+b_1)+b_2,
```

the selected representation is

```math
A_{\mathrm{MLP}}^{(\ell)}
=
\operatorname{GELU}\!\left(
  W_1\operatorname{LN}_2(U^{(\ell)})+b_1
\right)_{\mathrm{patch}}
\in\mathbb{R}^{196\times3072}.
```

This representation is arguably the closest ViT analogue of post-activation
CNN feature channels: it is nonlinear, spatially indexed by patch tokens, and
uses the same feature transformation at every token. It does not itself
introduce new cross-token communication; it transforms features that were
already contextualized by attention.

## Combining attention and MLP RVC

Raw attention and MLP activations should not be concatenated before computing
PEEK. Their feature dimensions and activation scales differ, and the
3072-dimensional MLP representation could dominate the 768-dimensional
attention representation for incidental reasons.

Instead, compute and normalize the branches independently:

```math
\mathbf r_{\mathrm{attn}}
=
\left[
  \operatorname{RVC}^{\mathrm{attn}}_1,\ldots,
  \operatorname{RVC}^{\mathrm{attn}}_{12}
\right],
```

```math
\mathbf r_{\mathrm{MLP}}
=
\left[
  \operatorname{RVC}^{\mathrm{MLP}}_1,\ldots,
  \operatorname{RVC}^{\mathrm{MLP}}_{12}
\right].
```

Two combinations were evaluated.

### Equal-weight layer profile

```math
\operatorname{RVC}^{\mathrm{avg}}_\ell
=
\frac{1}{2}\operatorname{RVC}^{\mathrm{attn}}_\ell
+
\frac{1}{2}\operatorname{RVC}^{\mathrm{MLP}}_\ell.
```

This preserves a single 12-block curve, but discards branch identity.

### Branch-aware joint profile

```math
\mathbf r_{\mathrm{dual}}
=
\left[
  \mathbf r_{\mathrm{attn}};
  \mathbf r_{\mathrm{MLP}}
\right]
\in\mathbb{R}^{24}.
```

This retains the distinction between contextual token mixing and nonlinear
feature transformation. It is the recommended representation when a downstream
method can accept more than one feature per block.

## Auxiliary RVC summaries

The experiment also records:

### Late-block support

```math
R_{\mathrm{late}}
=
\sum_{\ell=9}^{12}\operatorname{RVC}_\ell.
```

### RVC entropy

```math
H(\mathbf r)
=
-\sum_{\ell=1}^{12}
\operatorname{RVC}_\ell\log\operatorname{RVC}_\ell.
```

Higher values indicate that variance is more evenly distributed across blocks.

### RVC centroid

```math
C(\mathbf r)
=
\sum_{\ell=1}^{12}
\ell\,\operatorname{RVC}_\ell.
```

Larger values indicate a profile concentrated toward later blocks.

### Peak share

```math
M(\mathbf r)
=
\max_\ell\operatorname{RVC}_\ell.
```

## Experiments completed

### 1. Implementation pilot

A balanced 30-image pilot verified:

- all 12 hooks returned the expected token tensors;
- the class token was removed correctly;
- PEEK maps reshaped to $14\times14$;
- per-image RVC summed to one;
- the pretrained classifier used the correct Imagenette-to-ImageNet mapping;
- CSVs and figures were generated successfully.

This pilot contained only two mistakes and was not used for substantive
mistake-detection conclusions.

### 2. Full residual-token experiment

The residual representation was evaluated on all 3925 Imagenette validation
images. This established that the literal post-block-token extension is
operational and produces systematic block-wise profiles.

### 3. Matched qualitative comparison

Residual, attention-output, and MLP-GELU maps were generated for the same
validation images. The current qualitative impression is:

- attention-output PEEK often emphasizes small or fragmented details;
- MLP-GELU PEEK often covers larger or more coherent regions;
- residual-token maps are harder to interpret because they combine both
  branches with the identity path.

This is a hypothesis, not yet a validated result. The displayed maps are
standardized within each block and thresholded for visibility, so overlay colors
cannot be compared numerically across blocks.

### 4. Full representation comparison

All three representations were evaluated on the same complete validation set.
For mistake detection, incorrect predictions were the positive class.

The confidence baseline used predicted-class probability. RVC models used
standardized features and class-balanced logistic regression. Scores below are
from stratified five-fold out-of-fold predictions with a fixed random seed of
7; no example was scored by a model trained on that same example.

| Feature set | CV AUROC | CV average precision |
|---|---:|---:|
| Confidence only | 0.8837 | 0.5520 |
| Confidence + residual RVC | 0.8868 | 0.5469 |
| Confidence + MLP-GELU RVC | 0.8900 | 0.5654 |
| Confidence + attention-output RVC | 0.8926 | 0.5556 |
| Confidence + equal-weight attention/MLP RVC | 0.8909 | 0.5491 |
| Confidence + joint attention/MLP RVC | **0.8948** | **0.5674** |

The gains are modest and have not yet been tested for statistical significance
or replicated across architectures and datasets. They should be treated as
exploratory evidence of complementary branch information, not as a definitive
mistake-detection benchmark.

RVC without confidence produced:

| RVC feature set | CV AUROC | CV average precision |
|---|---:|---:|
| Equal-weight attention/MLP RVC | 0.7219 | 0.2592 |
| Joint attention/MLP RVC | 0.7561 | 0.3312 |

## Reproduction

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The expected dataset location is:

```text
data/imagenette2-160/val/
```

Download Imagenette if it is not already present:

```bash
mkdir -p data
curl -L --fail \
  https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz \
  -o data/imagenette2-160.tgz
tar -xzf data/imagenette2-160.tgz -C data
```

Run a quick balanced sample:

```bash
python vit_peek_experiment.py \
  --representation mlp-gelu \
  --max-images 100 \
  --batch-size 4 \
  --output outputs/vit_b16_mlp_100
```

Run all 3925 images for each representation:

```bash
python vit_peek_experiment.py \
  --representation residual \
  --max-images 0 \
  --batch-size 4 \
  --output outputs/vit_b16_full

python vit_peek_experiment.py \
  --representation mlp-gelu \
  --max-images 0 \
  --batch-size 4 \
  --output outputs/vit_b16_full_mlp_gelu

python vit_peek_experiment.py \
  --representation attention \
  --max-images 0 \
  --batch-size 4 \
  --output outputs/vit_b16_full_attention
```

Generate a fixed-image visualization:

```bash
python vit_peek_experiment.py \
  --representation mlp-gelu \
  --example-index 1834 \
  --output outputs/vit_b16_church_mlp_gelu
```

Generate the representation comparison:

```bash
python compare_vit_representations.py
```

The experiment automatically selects CUDA, Apple MPS, or CPU. Override this
with `--device`.

## Output files

Each experiment directory contains:

- `metrics.json`: classification and mistake-detection metrics.
- `per_image_block_rvc.csv`: PEEK variance and RVC for every image and block.
- `predictions.csv`: predictions, confidence, correctness, late RVC, RVC
  entropy, centroid, and peak share.
- `example_peek_maps.png`: raw maps and overlays for selected blocks.
- `example_peek_all_blocks.png`: thresholded overlays for all 12 blocks.
- `rvc_profile_correct_vs_incorrect.png`: mean RVC profiles with standard-error
  bands.
- `confidence_vs_late_rvc.png`: confidence versus late-block RVC.

Key completed output directories:

```text
outputs/vit_b16_full/
outputs/vit_b16_full_mlp_gelu/
outputs/vit_b16_full_attention/
outputs/vit_b16_church/
outputs/vit_b16_church_mlp_gelu/
outputs/vit_b16_church_attention/
outputs/vit_b16_comparison/
```

### Visual index

- [Representation comparison](outputs/vit_b16_comparison/representation_comparison.png)
- [Residual-token RVC profile](outputs/vit_b16_full/rvc_profile_correct_vs_incorrect.png)
- [MLP-GELU all-block example](outputs/vit_b16_church_mlp_gelu/example_peek_all_blocks.png)
- [Attention-output all-block example](outputs/vit_b16_church_attention/example_peek_all_blocks.png)
- [Residual-token all-block example](outputs/vit_b16_church/example_peek_all_blocks.png)

## Interpretation relative to existing ViT methods

This work is best viewed as forward-pass representation analysis, not a
prediction-attribution method.

- Raw attention visualization and attention rollout operate on token-to-token
  attention matrices. Attention rollout propagates those matrices across
  layers.
- Transformer relevance and attribution methods usually incorporate gradients,
  class information, residual connections, or relevance conservation.
- The present method operates on feature activations produced by the attention
  or MLP branches. It is class-agnostic, gradient-free, and requires a single
  forward pass.

Therefore, a PEEK overlay should not be described as a faithful explanation of
a specific prediction without additional causal or attribution validation.

Relevant starting points:

- Abnar and Zuidema, *Quantifying Attention Flow in Transformers*.
- Jain and Wallace, *Attention is not Explanation*.
- Chefer, Gur, and Wolf, *Transformer Interpretability Beyond Attention
  Visualization*.
- Wu et al., *Token Transformation Matters: Towards Faithful Post-hoc
  Explanation for Vision Transformer*.

## Limitations

1. Only one pretrained architecture and one ten-class dataset were evaluated.
2. Imagenette is a subset of the model's pretraining label space.
3. The experiment is post hoc; no ViT was trained or pruned using RVC.
4. Improved mistake-detection scores do not establish causal layer importance.
5. The embedding coordinates are basis-dependent. PEEK is computed
   feature-by-feature and is not invariant to arbitrary rotations of the hidden
   representation.
6. Attention output and MLP-GELU features differ in dimensionality and scale.
   Only their independently normalized RVC profiles should be combined.
7. Visual examples are selectively rendered and are not localization metrics.
8. The class token is excluded, so the analysis deliberately focuses on spatial
   patch organization rather than information stored only in the class token.
9. The current implementation assumes a square, fixed-resolution patch grid.
10. Logistic-regression comparisons use cross-validation, but branch selection
    and methodological decisions were informed by this dataset. A held-out
    confirmatory evaluation is still required.

## Potential experiments

### Highest priority

#### Quantify the apparent spatial-scale difference

Test whether attention-output maps are systematically finer and MLP-GELU maps
are broader using:

- spatial total variation;
- neighboring-patch or Moran autocorrelation;
- high-frequency Fourier or Laplacian energy;
- connected-component count and component area after a fixed standardized
  threshold;
- effective activation area, such as the fraction of patches containing 80% of
  absolute PEEK deviation.

The thresholds and statistics should be fixed before examining class-specific
results.

#### Replicate on held-out architectures

Evaluate at least:

- DeiT or another standard ViT;
- a hierarchical transformer such as Swin;
- a self-supervised transformer such as DINO;
- more than one model size or patch resolution.

Hierarchical models require stage-specific spatial grids and careful decisions
about how RVC is normalized across resolution changes.

#### Evaluate localization objectively

Use a dataset with segmentation masks or bounding boxes. Compare PEEK maps
against:

- pointing-game accuracy;
- mask overlap or localization AUROC;
- deletion/insertion tests;
- token ablation.

Include raw attention, attention rollout, gradient-based attribution, and
Transformer relevance propagation as baselines.

### Representation and fusion questions

- Compare attention output before and after its output projection.
- Preserve per-head value outputs and compute head-specific PEEK/RVC.
- Compare pre-GELU, post-GELU, and projected MLP outputs.
- Compare branch-wise RVC with residual-stream RVC using nested model
  selection.
- Learn a fusion weight only inside nested cross-validation or on a separate
  validation split; do not optimize fusion weights on the final test set.
- Determine whether a compact set of prespecified summaries can match the
  24-dimensional joint representation.
- Test whether branch complementarity persists after controlling for confidence
  and class identity.

### Causal and pruning experiments

- Mask high- and low-PEEK patches and measure prediction changes.
- Ablate attention or MLP branches with high versus low RVC.
- Test whether RVC predicts sensitivity to block removal.
- Compare RVC-guided transformer block pruning against magnitude, random,
  Taylor, and gradient-based criteria.
- Fine-tune after pruning and report accuracy–compute trajectories.

### Robustness and theory

- Test sensitivity to the positivity shift and $\epsilon$.
- Compare pseudo-entropy with normalized Shannon entropy, $L_1$, $L_2$, and
  variance-only controls.
- Study invariance under feature scaling, permutation, and orthogonal rotation.
- Separate between-token variance from within-token feature concentration.
- Analyze whether LayerNorm placement changes the statistic.
- Include or separately analyze the class token.
- Measure stability across random seeds, augmentations, corruptions, and input
  resolutions.
- Derive how attention mixing and token-wise MLP transformations affect PEEK
  variance under simplified assumptions.

## Suggested terminology

Use:

- **residual-token RVC** for post-block token representations;
- **attention-output RVC** for the attention branch's projected feature output;
- **MLP-GELU RVC** for expanded nonlinear MLP features;
- **dual-branch RVC** or **branch-aware RVC** for the concatenated attention and
  MLP profiles.

Avoid calling attention-output PEEK an "attention map": it is computed from
attention-produced feature activations, not from the attention-weight matrix.

## GitHub notes

The extracted dataset, dataset archive, model checkpoint, caches, generated
CSVs, and figures are local artifacts. Together, the dataset and checkpoint are
hundreds of megabytes. Before pushing, add or verify `.gitignore` rules for:

```text
.cache/
data/
__pycache__/
*.pyc
```

Decide deliberately whether to track `outputs/`. Small summary CSVs and selected
figures may be useful to retain; complete per-image outputs can instead be
regenerated from the scripts.
