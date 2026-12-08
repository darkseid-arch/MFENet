# GPU execution

These commands are for your training machine and were not executed during preparation.

Install Python 3.11, a CUDA-enabled PyTorch wheel selected from the [official installer](https://pytorch.org/get-started/locally/) and `python -m pip install -r requirements-gpu.txt`. No custom CUDA extensions or pretrained backbone weights are required. `pysodmetrics==1.7.1` is required for benchmark evaluation; see its [API reference](https://lartpang.github.io/PySODMetrics/api.html).

```bash
python gpu.py doctor
python gpu.py doctor --probe
python tools/check_runtime.py --device cuda:0
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --precision bf16
python gpu.py train --resume artifacts/gpu/last.pt
```

`doctor --probe` explicitly runs a CUDA forward/backward diagnostic; `check_runtime.py` runs numerical model checks. Neither was run by the preparer. `--dry-run` prints the native command without importing torch, inspecting CUDA, reading datasets or executing a model. CUDA requests fail explicitly when unavailable. Mixed precision requires CUDA; FP16 uses gradient scaling, BF16 requires hardware support. Loss reductions and spatial-softmax normalization use FP32.

Edit `gpu_config.json` paths and raw label conventions before training. The starting batch 2/workers 0/resize 256 is not a measured memory guarantee. Paper-oriented profiles use batch 24 and the same widths. Reduce batch first on memory exhaustion; altering feature widths, recurrence/stacks or input size changes the experiment. Very small feature maps with training batch 1 may need an explicit `freeze_bn=true` choice; it freezes BN running statistics, not affine weights.

Validation-selected training writes `best.pt` and `last.pt`. Full-training-count profiles write only `last.pt`; evaluate it after the final epoch. Resume preserves model/SGD/scheduler/AMP and RNG state at epoch boundaries and rejects incompatible settings. No bitwise equivalence across platforms, distributed training or mid-batch resume is claimed.

```bash
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/orssd/test.json --output artifacts/test.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image /data/remote_sensing.png --output artifacts/prediction
```

Outputs include a raw float32 probability map, grayscale saliency, thresholded mask, heatmap, overlay and metadata. Tiling uses CPU accumulation and one device tile at a time. Benchmark modes/normalization must be reported consistently; the code records them. Accuracy, speed and memory capacity remain unmeasured.
