# Paper mapping and implementation choices

Reference: Wang, Guo, Zhang and Wang, IEEE TGRS 60, article 5634819 (2022), DOI 10.1109/TGRS.2022.3224815. Relevant source locations are Figs. 2-7, Eqs. 1-39 and Section IV-C. The article names MFENet and points to `darkseid-arch/MFENet`. Historical source was not retrievable during preparation on 2026-12-08: the live public page returned HTTP 404, while a cached page showed an empty repository. This implementation was prepared from the paper, rather than recovered from a historical source archive. No reproduced result is claimed.

| Component | Files | Implementation |
|---|---|---|
| GFP / SPM | `mfenet/model.py`, `blocks.py` | Six stages, progressive decoder and per-level perception at rates 3/5/7 plus 1x1 |
| MFE / RCAM / RSAM | `blocks.py` | Serial residual channel and spatial processing with inter-level links |
| SFG / MSF / RAM / PFF | `blocks.py` | SE selection, four convolution branches, spatial recurrent attention, strip-context fusion |
| BOM / BA / BR / BF | `boundary.py` | Stacked saliency/boundary cross refinement, dilation 1/2/5, global-mask fusion |
| Cascade objective | `losses.py` | Per-image balanced positive/negative classification, local SSIM and saliency MSE |
| Training / metrics | `engine.py`, `metrics.py` | SGD schedule, disjoint protocols, PySODMetrics 1.7.1 |

## GFP dimensions and decoder

The prose states six symmetrical levels but refers to D(2)-D(6) as six units. Eqs. 1-3 specify x2 upsampling between D1-D5 and no upsampling between D5/D6. Figure 3 also draws an E0 stem. Channel counts and exact convolution repetitions are absent.

The code uses six encoder widths **32,64,128,256,256,256**. E1 is two 3x3 convolutions; E2 uses two 1x1; E3 two 3x3; E4 two 5x5; E5/E6 each use two residual blocks. Pooling occurs before E1-E5; E6 preserves E5 resolution. Thus output feature scales are 1/2,1/4,1/8,1/16,1/32,1/32. There is no additional E0 learned stage. Inputs are zero-padded to a multiple of 32 and cropped after final x2 restoration.

SPM follows Figure 3: ordinary 1x1 plus atrous 3x3 at rates 3/5/7, branch width max(8,C//4), concatenate and project with BN/ReLU. D6 concatenates E6 with SPM(E6); D1-D5 concatenate their SPM-processed skip with projected higher decoder features, resized to matching dimensions. Each decoder uses stride-one 3x3 transposed convolution and a same-stage kernel (3/1/3/5/3/3). All six outputs project to 64 channels for subsequent modules. Widths, exact skip placement, repetition counts, normalization and interpolation complete the diagram; they are not uniquely specified by the article.

## MFE and attention inconsistencies

RCAM follows Eqs. 4-6 and the prose: GAP -> 1x1 -> LeakyReLU -> 1x1 -> sigmoid, then `x+x*gate`. Figure 4 additionally shows max/average paths and normalization arrows whose axes/operations are unspecified; they are not silently interpreted as a unique extra mechanism. Reduction 16 and LeakyReLU slope 0.1 are choices.

RSAM's prose, diagram and Eqs. 7-9 disagree about pooling and whether Is has one or C channels. The code chooses a shape-consistent equation interpretation: `sigmoid(x + LeakyReLU(Conv1x1(sigmoid(Conv7x7(x)))))`, with explicit **C->1->C** projections. It does not claim to reproduce a separate unspecified max/average/L2 branch. RCAM links proceed shallow-to-deep; RSAM links return deep-to-shallow with bilinear additive alignment, completing the inter-level arrows of Figure 2.

## SFG

MSF uses SE then 1x1 reduction, four branches and concatenation/projection. The first branch uses 1x1 then 3x3. Branches 2-4 follow the prose: kernel 3/5/7, 1x1, then 3x3 dilation 3/5/7. Figure 5 reverses some depicted operation order; the prose is used deliberately. Hidden width max(8,C//4) and standard BN/ReLU are choices.

RAM implements Eqs. 10-15 using convolutional projections, tanh hidden updates, one-channel **softmax over all spatial positions**, sigmoid output memory and zero initial state. Each scale repeats **three** steps with shared weights, and the final hidden state is resized/passed to the next deeper scale. Kernel sizes (3x3 hidden, 1x1 score/output), step count and inter-scale transfer are unspecified choices. Applying the memory as `x+x*memory` completes the unspecified interface from RAM to PFF. The spatial attention is not multiplied by HW; its scale therefore changes with image resolution as in the normalized equation. It is not a stock LSTM or GRU.

PFF follows Eqs. 16-18, treating `low` as the finer skip and `high` as the coarser semantic feature regardless of the reversed labels in Figure 5. High features use parallel 3x3 dilation **1/3/5**, concatenation and projection. Horizontal and vertical means are expanded/concatenated to implement axial strip context. Fusion is a 3x3 transform of low-projection + high, multiplied by a projected strip-context feature, without an additional sigmoid not present in Eq. 18. These exact rates, channel grouping/projection and strip-combination choices are not specified in the paper.

## BOM

BA uses **two** stacked simultaneous updates: saliency + Conv(cat(saliency,edge)), and edge + Conv(edge * aligned higher-level saliency). Texture seeds are projected GFP decoder features. BR follows Eqs. 23-26 with 3x3 preprocessing, parallel rates **1/2/5**, concatenation, 1x1 projection and an additive residual. The overloaded splice/add symbols are resolved as addition at the residual.

BF follows the three mask paths of Eqs. 27-32. Global context is GAP of the current refined boundary feature, broadcast to its spatial size. Sigmoid projections form global/low/high masks; masked branches are transformed and concatenated, then added to a transform of concatenated global/low/high features. Figure 7 draws plus symbols where the prose specifies mask multiplication; the equation/prose mask interpretation is used. A coarse-to-fine fused feature includes each BA saliency residual, so every level contributes to the final finest head. Stack count, texture seed, aligned cross-level routing, mask projection, final saliency connection and single 1x1 output head are completion choices. No untrained auxiliary edge head is presented as a prediction.

## Cascade loss and protocols

Default objective is Eq. 33's equal-weight sum. Classification is the **sum** of separately averaged positive and negative natural-log likelihoods per image (Eq. 34), not ordinary frequency-weighted BCE or an extra factor 1/2. An absent class contributes zero and all-void images are excluded from classification averaging. SSIM uses valid-support local box statistics, window 11, C1=0.01^2/C2=0.03^2. Its local window, box-vs-Gaussian choice and constants are absent in the article. Ignored pixels do not enter neighborhoods or center reductions. All-void batches return differentiable zero.

Despite its name, Eq. 36 compares the **saliency prediction to the full binary GT**, not an independently derived contour mask. The MSE term follows that definition. This package therefore does not add an edge-GT loss or unspecified intermediate deep-supervision terms. Intermediate boundary features receive gradients through final saliency fusion.

The paper gives SGD, batch 24, 100 epochs, Xavier initialization, lr=1e-4 for 40 epochs and exponential decay thereafter. Completion settings: momentum 0.9, weight decay 0, gamma **0.95 per epoch** starting epoch 41, zero biases, gradient clip 1, seed 42, full-image resizing 256, horizontal/vertical flips and quarter rotations. No input size, momentum, decay factor or complete preprocessing protocol is supplied. GPU batch 2/workers 0 is an unmeasured convenience setting with unchanged widths.

Paper-oriented profiles keep all official training images, use no validation selection and save `last.pt` at the fixed final epoch. The convenient holdout profile selects `best.pt` using validation **MAE_raw**, never test scores. A 10% grouped holdout from training changes the training count and must be reported separately. Dataset-wide results use per-image metric aggregation. PySODMetrics min-max/uint8 normalization is explicit and disableable; raw sigmoid MAE is always reported separately. F-measure beta parameter equals beta squared 0.3; S-measure alpha defaults to 0.5. Additional E-measure is not presented as a metric defined by this article.

All implementation and experimental claims remain subject to target-machine numerical checks and real-data training. No local model execution, pretrained weights, reproduced tables, measured FPS or measured GPU-memory capacity are supplied.
