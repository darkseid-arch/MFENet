# Utilities

* `check_source.py`: static-only source/config/link/embedded-image verification; imports no torch or model.
* `check_runtime.py`: numerical network/loss/gradient/metric/inference checks for the target machine; supplied, not executed during preparation.
* `embed_prediction.py`: embeds an existing input and actual saliency result into standalone HTML without inference; requires Pillow.

Root `prepare_data.py` builds grouped manifests and training-only validation holdouts. Root `demo.py` serves the viewer or explicitly runs target-machine prediction. No numerical smoke test is run automatically by opening the demo.
