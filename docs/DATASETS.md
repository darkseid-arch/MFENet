# Dataset setup

The paper uses **ORSSD** (800 images, train/test 600/200), **EORSSD** (2,000, 1,400/600) and **ORSI-4199** (4,199, 2,000/2,199). These are binary salient-object tasks even though salient objects belong to several semantic categories. Do not create an aircraft/ship/etc. multiclass model from these settings.

Acquire the datasets and their actual split lists from their maintainers under the original terms. No automatic downloader, fabricated dataset endpoint or full benchmark copy is provided. The Figure 8 viewer crops have publication resolution and must not replace original training/testing arrays.

## Native manifest

Each row has `image`, `mask`, `group`. Paths resolve relative to the manifest. Pairing is by identical relative stem, optional `--mask-suffix` and `--mask-extension`. Input glob defaults to `**/*.jpg`; use `--image-glob "**/*.png"` for PNG releases. Image and mask sizes must agree. Readable inputs are HW grayscale or HWC RGB/selected-band PNG/JPEG/TIFF/NPY; masks are integer HW or exact RGB color maps. Grayscale is repeated to three channels by default. No hidden input normalization is performed beyond division by `image_scale`.

Default raw label values are **0 background, 1/255 foreground** and no void values. Fractional or antialiased labels are rejected. Set `label_mode=indexed` for internal 0/1 with optional 255 void; set `label_mode=color` and `label_colors=[[0,0,0],[255,255,255]]` for exact RGB masks. Unknown colors fail. Training supports explicit ignore values, but S-measure/SSIM benchmark evaluation requires complete masks and rejects void pixels.

## Official full-training-count protocol

```bash
python prepare_data.py manifest --images /datasets/ORSSD/train/images --masks /datasets/ORSSD/train/masks --output data/orssd/train_all.json
python prepare_data.py manifest --images /datasets/ORSSD/test/images --masks /datasets/ORSSD/test/masks --output data/orssd/test_all.json
python run.py train --config configs/orssd.json --device cuda:0
python run.py evaluate --checkpoint artifacts/orssd/last.pt --manifest data/orssd/test_all.json --device cuda:0 --output artifacts/orssd/test_metrics.json
```

Equivalent configurations are provided for `eorssd` and `orsi4199`. Create the corresponding `train_all.json` and `test_all.json`. Use the real official file memberships; a random train/test split is not a recovered benchmark protocol. The code does not infer historical membership from image counts. These profiles have `data.val=null` and `training.select_best=false`; no test evaluation occurs in the training loop.

## Validation-selected convenience protocol

```bash
python prepare_data.py holdout --train data/orssd/train_all.json --test data/orssd/test_all.json --output data/orssd --val-fraction .1 --seed 42
python gpu.py train
python gpu.py validate --manifest data/orssd/test.json --output artifacts/test_metrics.json
```

The holdout samples original **training groups only**, copying test membership unchanged. For 600 independent ORSSD training groups, the default yields 540 train/60 validation/200 test. It is not the paper's 600-image training protocol. Use `--group-regex` while building manifests when filenames are derived patches; capture the original parent scene. Group/image/mask overlap is rejected across splits. Duplicate content under different filenames needs a separate data audit.

Training performs whole-image resize to 256 and paired flips/quarter rotations. Mask interpolation is nearest neighbor, image interpolation bilinear. Evaluation defaults to resize then original-size restoration. Optional overlapping tiling preserves pixel coordinates but changes global/recurrent context; compare methods using the same inference and normalization policy.
