# Validation status

Source preparation follows the owner's instruction **not to run models locally**. No model package was imported; no DataLoader was iterated; no neural forward/backward, training, inference or CUDA probe was executed. Numerical correctness, paper-score reproduction, GPU memory use and runtime speed are unmeasured.

`tools/check_source.py` uses standard-library AST/JSON/HTML/hash inspection only. It checks Python syntax and local imports, configuration/model fields, split-selection settings, local documentation links, English text, real-image/reference embedding and image hashes. Viewer JavaScript is separately checked with Node's syntax parser. This establishes source/artifact consistency, not mathematical or hardware correctness.

The target-machine script `python tools/check_runtime.py --device cuda:0` is supplied but **not executed here**. It checks odd-size output, finite gradients through GFP/MFE/SFG/BOM, all-positive/all-negative classification stability, ignored-pixel invariance and all-void differentiable zero, raw-255 foreground decoding, spatial-softmax normalization, checkpoint restoration, original-size tiled inference, perfect-mask saliency metrics and scene leakage rejection. Compact widths are used. No paper experiment is replaced by these checks.

Static results and viewer-review limits are recorded in `SOURCE_CHECKS.json`, `VIEWER_CHECKS.json` and the release report. A full training/resume equivalence experiment, actual imported-prediction browser exercise and full-dataset benchmark evaluation remain target-machine work.
