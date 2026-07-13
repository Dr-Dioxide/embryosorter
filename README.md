# EmbryoSorter (Web)

A browser-based tool that detects and crops organisms from a plate photo.
Nothing to install — open the page and it runs entirely in your browser,
using the same [Cellpose](https://github.com/MouseLand/cellpose) `cyto3`
detection model as the desktop version, running client-side via
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/).

**Live app:** https://dr-dioxide.github.io/embryosorter/

## How to use it

1. Open the live app link above.
2. **① Load Image** — click **Choose Image…** and pick a photo of your plate
   (.jpg, .png, etc.).
3. **② Settings** — adjust before detecting:
   - **Organism diameter (px)** — the typical pixel width of one organism in
     your photo.
   - **Sensitivity** — lower values detect more (including faint) organisms;
     higher values are more conservative.
   - **Crop padding (px)** — extra margin included around each saved crop.
4. **③ Run Detection** — click **Detect Organisms**. Detection runs entirely
   on your computer; larger photos take longer.
5. **Review the results** on the right-hand list:
   - Each detected organism is listed with a thumbnail and a checkbox —
     uncheck (or click ✕ to delete) any that aren't real organisms.
   - Click **✏ Draw Missed Organism**, then click-and-drag on the image to
     add a box around anything the model missed.
   - **Select All** / **Deselect All** speed up reviewing a large batch.
6. Click **✓ Save Selected (.zip)**. A file named `embryosorter_crops.zip`
   downloads, containing one JPEG per approved organism
   (`organism_0001.jpg`, `organism_0002.jpg`, …).

All image processing happens locally in your browser — nothing is uploaded
anywhere.

## Next step

Unzip the crops and sort them into categories to train a model in
[Google Teachable Machine](https://teachablemachine.withgoogle.com/), then
classify a whole folder at once with the companion tool,
[EmbryoClassifier](https://dr-dioxide.github.io/embryoclassifier/)
([repo](https://github.com/Dr-Dioxide/embryoclassifier)).

## Files in this repository

- `index.html` — the app itself
- `js/` — detection pipeline (preprocessing, ONNX inference, flow-based mask
  reconstruction, QC/review UI)
- `lib/` — bundled third-party libraries (ONNX Runtime Web, JSZip)
- `models/cyto3_flows.onnx` — the Cellpose `cyto3` model, converted to ONNX

## Desktop version

A Python desktop version of EmbryoSorter (with additional QC review modes)
is also available for instructors and students who prefer a local install —
ask your instructor for it.
