# Real-image demonstration

Open `demo.html` after downloading. All six **Figure 8, PDF page 9** input/reference pairs are embedded: two ORSSD, two EORSSD and two ORSI-4199 examples. The reference panel is a published qualitative mask excerpt. The model-output panel initially stays empty. No model runs in JavaScript and no accuracy score is inferred from the figure masks.

Select an example, or load your own input. Generate an actual prediction on your target machine:

```bash
python gpu.py predict --image assets/real_imagery/orssd_aircraft.png
```

Load `artifacts/gpu/prediction/saliency.png` (or its matching `mask.png`) into the viewer. Dimensions must match the selected input. Adjust opacity and export input/overlay comparison. When your own input is selected, the published reference panel is cleared; it is not treated as your image's annotation. Files stay in the browser.

Create a standalone HTML containing one actual prediction:

```bash
python demo.py --checkpoint artifacts/gpu/best.pt --image assets/real_imagery/orssd_aircraft.png --device cuda:0 --output artifacts/aircraft_demo
```

This command runs target-machine inference, then embeds the resulting saliency PNG. Alternatively embed existing files without running a model:

```bash
python tools/embed_prediction.py --image /data/input.png --saliency artifacts/prediction/saliency.png --output artifacts/real_prediction_demo.html
```

Optional local serving: `python demo.py --serve --port 8765`, then open `http://127.0.0.1:8765/demo.html`. Stop with Ctrl+C. The default viewer does not need a server or network connection. The publication crops/reference panels are not full-resolution dataset samples, a complete benchmark, trained predictions or openly relicensed imagery. See [attribution](assets/real_imagery/README.md).
