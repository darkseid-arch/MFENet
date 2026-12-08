# Profiles

* Root `gpu_config.json`: ORSSD with a grouped validation holdout; batch 2/workers 0; select best validation MAE_raw.
* `orssd.json`, `eorssd.json`, `orsi4199.json`: all official training images, official test membership, no validation selection; batch 24/workers 4; evaluate the fixed final `last.pt`.

All profiles use the same widths, input size 256, SGD schedule and cascade objective. Dataset profile paths resolve from this directory; root GPU paths resolve from the repository root. Adjust them to actual manifests. Model input bands must match `data.channels`; binary masks use raw 0 versus 1/255. Check [dataset protocols](../docs/DATASETS.md) before comparing results.

`use_mfe/use_sfg/use_bom` are explicit ablations. Disabled modules remain registered but unused, and receive no gradients. Change ablations in a new run, not on resume. Widths, RAM steps, boundary stacks, input size, augmentation and decay factor are documented completion choices, not a recovered historical configuration.
