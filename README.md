# MFENet

PyTorch code accompanying **Multiscale Feature Enhancement Network for Salient Object Detection in Optical Remote Sensing Images**.

Zhen Wang, Jianxin Guo, Chuanlei Zhang and Buhong Wang. *IEEE Transactions on Geoscience and Remote Sensing*, volume 60, article 5634819, 2022. [Paper DOI](https://doi.org/10.1109/TGRS.2022.3224815).

MFENet contains global feature perception (**GFP**), mixed feature enhancement (**MFE**), semantic feature guidance (**SFG**) and boundary optimization (**BOM**). The implementation includes six encoder-decoder levels, spatial perception, residual channel/spatial attention, recurrent spatial attention, progressive feature fusion, cross-boundary refinement and a classification/SSIM/MSE cascade loss. GPU training, checkpoint resume, original-size evaluation and saliency prediction are provided. Code and documentation are English. [Paper mapping and implementation choices](docs/IMPLEMENTATION.md).

## Real aerial imagery demo

Download and open [demo.html](demo.html). It embeds six real optical remote sensing images from **Figure 8**, covering ORSSD, EORSSD and ORSI-4199, alongside their published reference masks. The model-output panel stays empty until an actual prediction is imported. Published reference masks are figure excerpts, not newly computed predictions or benchmark annotation files. The viewer works offline and supports image selection, your image/result, opacity control and comparison export. See [DEMO.md](DEMO.md) and [image attribution](assets/real_imagery/README.md).

![Real aerial inputs and published reference masks](assets/demo_preview.png)

## Install on the training machine

Use Python 3.11 and a CUDA-enabled PyTorch build suited to the NVIDIA driver. Install PyTorch using the [official selector](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install your matching CUDA PyTorch wheel first.
python -m pip install -r requirements-gpu.txt
python gpu.py doctor
```

No torchvision backbone, custom CUDA operator or automatic model-weight download is required. SOD evaluation uses **PySODMetrics 1.7.1**. Installation compatibility and GPU memory use were not measured during preparation. See [GPU.md](GPU.md).

## Prepare your data

Obtain authorized ORSSD/EORSSD/ORSI-4199 images and annotations. The article uses train/test counts **600/200**, **1400/600** and **2000/2199**, respectively. Preserve the published train/test membership. No full dataset, original split list or pretrained checkpoint is bundled. Example figure crops are for the viewer only.

Manifests are JSON lists; paths resolve relative to each manifest. `group` identifies an original scene before patching:

```json
[{"image":"../images/scene01.jpg","mask":"../masks/scene01.png","group":"scene01"}]
```

Binary masks use raw **0 background and 1/255 foreground**, decoded to internal 0/1. Raw 255 is foreground, not void. Unknown values fail rather than silently changing the task. Edit the configuration for indexed/color annotations. Source groups, image paths and mask paths must be disjoint between splits.

```bash
python prepare_data.py manifest --images /data/ORSSD/train/images --masks /data/ORSSD/train/masks --output data/orssd/train_all.json
python prepare_data.py manifest --images /data/ORSSD/test/images --masks /data/ORSSD/test/masks --output data/orssd/test_all.json
python prepare_data.py holdout --train data/orssd/train_all.json --test data/orssd/test_all.json --output data/orssd --val-fraction .1
```

Adapt image glob/mask extension to your release. For patches add `--group-regex` with the first capture identifying the original parent scene. The optional holdout creates `train.json`, `val.json`, `test.json` from the original training groups while leaving test membership intact. This validation protocol changes the effective training count and is separate from the paper's full-training-count protocol. [Dataset instructions](docs/DATASETS.md).

## Train and resume

The convenient GPU profile uses batch 2/workers 0 and the separate validation holdout. Paper-oriented dataset profiles use batch 24/workers 4, all official training images, no validation selection and a fixed final checkpoint. Both share the same architecture and 256 resizing, which is an explicit completion choice because input preprocessing size is unspecified.

```bash
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
python run.py train --config configs/orssd.json --device cuda:0
```

The paper specifies SGD, 100 epochs, Xavier initialization and lr=1e-4 for the first 40 epochs followed by exponential decay. This package uses zero biases, momentum 0.9, weight decay 0, decay factor 0.95 per subsequent epoch and gradient clipping 1; the unstated settings are documented choices. Widths, recurrence count and boundary stacks are configurable.

`last.pt` stores the model, optimizer, schedule, precision/scaler, epoch, best validation raw MAE, split entries and Python/NumPy/PyTorch/CUDA/DataLoader RNG state. Resume checks architecture, data, split entries and schedule/precision settings. With validation selection enabled, `best.pt` minimizes **validation MAE_raw**; the official test split never selects a checkpoint. With the full-training-count profiles, evaluate `last.pt` after the configured final epoch. No distributed or mid-batch resume is implemented.

## Validate and predict

```bash
python gpu.py validate
python gpu.py validate --manifest data/orssd/test.json --output artifacts/test_metrics.json
python gpu.py predict --image assets/real_imagery/orssd_aircraft.png
python run.py evaluate --checkpoint artifacts/orssd/last.pt --manifest data/orssd/test_all.json --device cuda:0 --output artifacts/orssd/test_metrics.json
```

Inference defaults to full-image resize/restoration at 256, preserving output dimensions. An explicit `--mode tile --size 256 --overlap 64` option blends overlapping sigmoid probabilities on CPU. Because recurrent attention uses spatial softmax, tiled inference changes global context; report the chosen protocol and do not mix it with resize results.

Evaluation reports MAE, **MAE_raw**, S-measure, max/mean/adaptive F-measure (beta squared 0.3) and 256-threshold PR curves; E-measure is an additional metric. Default library normalization is recorded, and `--no-metric-normalize` disables it. Structural benchmark metrics require fully annotated evaluation masks. No paper scores are inserted into result files.

Prediction files include `saliency.png`, `mask.png`, `heatmap.png`, `overlay.png`, `input.png`, float32 `probability.npy` and `metadata.json`. Import a matching saliency PNG into the viewer to inspect an actual result.

## Layout and checks

```text
mfenet/       GFP, MFE, SFG, BOM, cascade loss, data, metrics and inference
configs/      ORSSD/EORSSD/ORSI-4199 paper-oriented profiles
docs/         Paper mapping, dataset protocols and completion choices
assets/       Six real imagery/reference pairs with provenance
tools/        Static checks, target-machine numerical checks and HTML export
gpu.py        doctor / train / validate / predict
run.py        Native train / evaluate / predict
demo.html     Standalone real-imagery viewer
demo.py       Viewer server or target-machine real-image inference
```

The source is prepared from the supplied article. Static checks do not establish equivalence to historical code or reproduce experimental scores. Numerical target-machine checks are supplied in [tools/check_runtime.py](tools/check_runtime.py); see [VALIDATION.md](VALIDATION.md). No model imports, forward/backward, training, inference or CUDA probes were run locally.

Code: [MIT](LICENSE). Publication-derived example imagery and reference masks retain separate rights in [THIRD_PARTY.md](THIRD_PARTY.md) and are excluded from the code license.
