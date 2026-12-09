# PillGuard AI — Updated Bulk Dataset Prediction Project

## What was fixed

- The dataset scanner now finds JPG, JPEG, PNG and WEBP images anywhere inside the ZIP, not only inside a folder named `normal` or `defect`.
- Folder labels are detected from parent folders named `normal`, `defect`, `defective`, `defect all`, `defect-sample` and common variants. Images without a recognized class folder are still predicted and shown with the folder label `Unknown`.
- The model preprocessing now preserves RGB colour and resizes to 300 × 300. The old code converted images to grayscale and applied histogram equalization, which did not match the bundled RGB model.
- The prediction threshold in `model_config.json` is now actually used to choose Normal or Defective.
- Bulk predictions run in batches of 16. Results are written to a CSV report and displayed in a paginated image gallery (60 images per page).
- The previous report is cleared when a new ZIP is uploaded, so a failed upload cannot show stale results.
- ZIP paths are checked before extraction, and limits are applied to archive entry count and uncompressed size.

## Windows setup (PowerShell)

1. Extract the downloaded ZIP.
2. Open PowerShell in the `PillGuard_AI_complete` folder (the folder containing `app.py` and `requirements.txt`).
3. Create and activate a virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

4. Install the packages:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

5. Start the website:

```powershell
python app.py
```

6. Open this address in Chrome:

`http://127.0.0.1:5000`

Keep the PowerShell window open while the website is running.

## Dataset upload

1. Open **Dataset** from the navigation bar or go to `http://127.0.0.1:5000/dataset`.
2. Select the dataset `.zip` file.
3. Click **Upload ZIP & Analyze All Images**.
4. Keep the tab and the server running until the analysis response appears.
5. The page shows total images, source-folder counts, predicted Normal and Defective counts, and an image-by-image gallery.
6. Use **Previous / Next** to browse the gallery or download the CSV report.

Supported image formats: `.jpg`, `.jpeg`, `.png`, `.webp`.

Example ZIP structures supported:

```text
dataset.zip
└── dataset-folder/
    ├── normal/
    │   ├── pill_001.jpg
    │   └── pill_002.jpg
    ├── defect all/
    │   └── pill_003.jpg
    └── defect-sample/
        └── pill_004.jpg
```

Images can also be nested in other folders or stored directly in the ZIP. They will still be predicted; if no recognized class folder is found above an image, its source label is `Unknown`.

## Important model / accuracy note

The bundled `.keras` model is a binary sigmoid model with 300 × 300 × 3 input and an internal pixel rescaling layer. The application now sends RGB images at the expected size and uses the direction in `model_config.json`.

Current configuration:

```json
{
  "threshold": 0.5,
  "defective_when_high": false
}
```

`defective_when_high: false` means a model score at or above the threshold is interpreted as **Normal**; a lower score is interpreted as **Defective**. This output direction must be confirmed against the original training label mapping or a separate labelled validation set. If your training setup used the opposite class mapping, change it to `true`.

No software change can guarantee 100% correct predictions. A high confidence value is the model's confidence under its current mapping, not proof that the pill is actually normal or defective. For a meaningful accuracy measurement, use a separate test dataset with verified labels and calculate a confusion matrix, precision, recall, F1-score and accuracy. Do not use this prototype as the only quality-control or medicine-safety decision system.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'tensorflow'`**: activate the `.venv` and run `python -m pip install -r requirements.txt` again.
- **`No module named 'flask'`**: same fix; install the requirements inside the active virtual environment.
- **`app.py not found`**: you are in the wrong folder. Run `dir` and confirm that `app.py` and `requirements.txt` are listed together.
- **Browser says connection reset**: look at the PowerShell window for the first traceback. The model must load successfully and the computer must have enough RAM for TensorFlow and the dataset.
- **Some images show an error**: those files may be corrupt, unsupported, or unreadable. The CSV lists the error for each file.
- **Very large ZIP**: upload is limited to 2 GB compressed, 8 GB uncompressed, and 200,000 ZIP entries. Processing 10,000 images can take time; do not close the browser tab or stop the Flask server while the request is running.
