from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_from_directory, abort
from werkzeug.utils import secure_filename
from datetime import datetime
import os, sqlite3, zipfile, shutil

from backend.predictor import predict_pill, predict_pill_batch, load_model, MODEL_PATH

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset_uploads")
DB_PATH = os.path.join(BASE_DIR, "pillguard.db")
ALLOWED = {"png", "jpg", "jpeg", "webp"}
DATASET_EXTENSIONS = ALLOWED
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATASET_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = "pillguard-ai"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # up to 2 GB dataset ZIP


def allowed_file(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED


def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            result TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )""")


def save_history(filename, result, confidence):
    with sqlite3.connect(DB_PATH) as con:
        con.execute("INSERT INTO predictions(filename,result,confidence,created_at) VALUES(?,?,?,?)",
                    (filename, result, confidence, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))


def _folder_label_for_path(image_path, root):
    """Find the nearest recognized class-folder name in the image's parent chain."""
    labels = {
        "normal": "Normal",
        "defect": "Defective",
        "defective": "Defective",
        "defect all": "Defective",
        "defect-all": "Defective",
        "defect-sample": "Defective",
        "defect sample": "Defective",
        "defect_sample": "Defective",
        "defective all": "Defective",
    }
    current = os.path.dirname(image_path)
    root = os.path.realpath(root)
    while os.path.realpath(current).startswith(root):
        folder = os.path.basename(current).strip().lower()
        if folder in labels:
            return labels[folder]
        if os.path.realpath(current) == root:
            break
        current = os.path.dirname(current)
    return "Unknown"


def find_dataset_images(root):
    """Include every supported image in the archive, not only images in named class folders."""
    found = []
    seen = set()
    for dirpath, dirnames, filenames in os.walk(root):
        # Ignore common non-dataset folders.
        dirnames[:] = [d for d in dirnames if d not in {"__MACOSX", ".git", "__pycache__"}]
        for filename in filenames:
            if not allowed_file(filename):
                continue
            path = os.path.join(dirpath, filename)
            real = os.path.realpath(path)
            if real in seen:
                continue
            seen.add(real)
            found.append((path, _folder_label_for_path(path, root)))
    found.sort(key=lambda item: os.path.relpath(item[0], root).lower())
    return found


def dataset_stats(samples):
    stats = {"normal": 0, "defective": 0, "other": 0}
    for _path, label in samples:
        if label == "Normal":
            stats["normal"] += 1
        elif label == "Defective":
            stats["defective"] += 1
        else:
            stats["other"] += 1
    stats["total"] = len(samples)
    return stats

init_db()

@app.route("/")
def home(): return render_template("index.html")
@app.route("/about")
def about(): return render_template("about.html")
@app.route("/architecture")
def architecture(): return render_template("architecture.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    results = []
    if request.method == "POST":
        files = [f for f in request.files.getlist("images") if f and f.filename]
        if not files:
            old = request.files.get("image")
            if old and old.filename: files = [old]
        if not files:
            flash("Please choose at least one pill image.", "danger")
        else:
            for f in files:
                if not allowed_file(f.filename):
                    results.append({"filename": f.filename, "error": "Only JPG, JPEG, PNG and WEBP are supported."})
                    continue
                name = secure_filename(f.filename)
                stem, ext = os.path.splitext(name)
                target = os.path.join(UPLOAD_FOLDER, name)
                n = 1
                while os.path.exists(target):
                    name = f"{stem}_{n}{ext}"; target = os.path.join(UPLOAD_FOLDER, name); n += 1
                f.save(target)
                item = {"filename": name}
                try:
                    pred = predict_pill(target); item.update(pred)
                    save_history(name, pred["result"], pred["confidence"])
                except Exception as exc:
                    item["error"] = str(exc)
                results.append(item)
            if any("result" in x for x in results): flash("AI prediction completed successfully.", "success")
    return render_template("predict.html", results=results)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    f = request.files.get("image")
    if not f or not f.filename or not allowed_file(f.filename):
        return jsonify({"error": "Please upload a JPG, JPEG, PNG or WEBP image."}), 400
    name = secure_filename(f.filename); target = os.path.join(UPLOAD_FOLDER, name); f.save(target)
    try:
        pred = predict_pill(target); save_history(name, pred["result"], pred["confidence"])
        return jsonify({"filename": name, **pred})
    except Exception as exc: return jsonify({"error": str(exc)}), 500

@app.route("/history")
def history():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return render_template("history.html", predictions=rows)

@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    stats = None
    analysis = None
    extract_root = os.path.join(DATASET_FOLDER, "current")
    report_path = os.path.join(DATASET_FOLDER, "bulk_prediction_report.csv")

    if request.method == "POST":
        f = request.files.get("dataset_zip")
        if not f or not f.filename or not f.filename.lower().endswith(".zip"):
            flash("Please choose a dataset ZIP file.", "danger")
        else:
            safe = secure_filename(f.filename) or "dataset.zip"
            zip_path = os.path.join(DATASET_FOLDER, safe)
            f.save(zip_path)
            # Never display an old report if this upload fails or contains no images.
            if os.path.isfile(report_path):
                os.remove(report_path)
            if os.path.isdir(extract_root):
                shutil.rmtree(extract_root)
            os.makedirs(extract_root, exist_ok=True)
            try:
                # Validate paths and archive size before extraction.
                with zipfile.ZipFile(zip_path) as archive:
                    members = archive.infolist()
                    if len(members) > 200000:
                        raise ValueError("The ZIP contains too many entries (limit: 200,000).")
                    uncompressed_size = sum(member.file_size for member in members)
                    if uncompressed_size > 8 * 1024 * 1024 * 1024:
                        raise ValueError("The uncompressed dataset is larger than the 8 GB safety limit.")
                    root_real = os.path.realpath(extract_root)
                    for member in members:
                        destination = os.path.realpath(os.path.join(extract_root, member.filename))
                        if not (destination == root_real or destination.startswith(root_real + os.sep)):
                            raise ValueError("The ZIP contains an unsafe file path.")
                    archive.extractall(extract_root)

                samples = find_dataset_images(extract_root)
                stats = dataset_stats(samples)
                if not samples:
                    flash("ZIP extracted, but no JPG, JPEG, PNG or WEBP images were found.", "warning")
                else:
                    import csv
                    completed = 0
                    errors = 0
                    with open(report_path, "w", newline="", encoding="utf-8-sig") as csvfile:
                        writer = csv.DictWriter(csvfile, fieldnames=[
                            "filename", "actual_folder_label", "predicted_result",
                            "confidence_percent", "normal_probability_percent",
                            "defect_probability_percent", "model_score", "threshold",
                            "status", "error"
                        ])
                        writer.writeheader()
                        batch_results = predict_pill_batch(
                            [sample[0] for sample in samples], batch_size=16
                        )
                        for (image_path, actual), prediction in zip(samples, batch_results):
                            relative_name = os.path.relpath(image_path, extract_root).replace(os.sep, "/")
                            if isinstance(prediction, Exception):
                                writer.writerow({
                                    "filename": relative_name,
                                    "actual_folder_label": actual,
                                    "predicted_result": "",
                                    "confidence_percent": "",
                                    "normal_probability_percent": "",
                                    "defect_probability_percent": "",
                                    "model_score": "",
                                    "threshold": "",
                                    "status": "ERROR",
                                    "error": str(prediction)
                                })
                                errors += 1
                            else:
                                writer.writerow({
                                    "filename": relative_name,
                                    "actual_folder_label": actual,
                                    "predicted_result": prediction["result"],
                                    "confidence_percent": prediction["confidence"],
                                    "normal_probability_percent": prediction["normal_probability"],
                                    "defect_probability_percent": prediction["defect_probability"],
                                    "model_score": prediction["score"],
                                    "threshold": prediction["threshold"],
                                    "status": "OK",
                                    "error": ""
                                })
                                completed += 1

                    with open(report_path, newline="", encoding="utf-8-sig") as csvfile:
                        rows = list(csv.DictReader(csvfile))
                    analysis = {
                        "processed": completed,
                        "errors": errors,
                        "total": len(samples),
                        "predicted_normal": sum(1 for row in rows if row.get("predicted_result", "").lower() == "normal"),
                        "predicted_defective": sum(1 for row in rows if row.get("predicted_result", "").lower() == "defective"),
                        "unknown_labels": sum(1 for row in rows if row.get("actual_folder_label") == "Unknown")
                    }
                    flash(
                        f"Dataset analyzed: {completed} image(s) predicted; {errors} image(s) could not be read.",
                        "success" if completed else "warning"
                    )
            except zipfile.BadZipFile:
                flash("This file is not a valid ZIP archive.", "danger")
            except (OSError, ValueError, zipfile.LargeZipFile) as exc:
                flash(f"Could not process dataset ZIP: {exc}", "danger")
            except Exception as exc:
                app.logger.exception("Dataset analysis failed")
                flash(f"Dataset analysis failed. Check the VS Code terminal for details. Error: {exc}", "danger")

    if stats is None and os.path.isdir(extract_root):
        stats = dataset_stats(find_dataset_images(extract_root))
    if analysis is None and os.path.isfile(report_path):
        try:
            import csv
            with open(report_path, newline="", encoding="utf-8-sig") as csvfile:
                rows = list(csv.DictReader(csvfile))
            analysis = {
                "processed": sum(1 for row in rows if row.get("status") == "OK"),
                "errors": sum(1 for row in rows if row.get("status") == "ERROR"),
                "total": len(rows),
                "predicted_normal": sum(1 for row in rows if row.get("predicted_result", "").lower() == "normal"),
                "predicted_defective": sum(1 for row in rows if row.get("predicted_result", "").lower() == "defective"),
                "unknown_labels": sum(1 for row in rows if row.get("actual_folder_label") == "Unknown")
            }
        except Exception:
            analysis = None
    # Load result rows for the image gallery. Pagination keeps 10,000-image datasets responsive.
    result_rows = []
    page = max(1, request.args.get("page", default=1, type=int) or 1)
    per_page = 60
    if os.path.isfile(report_path) and os.path.isdir(extract_root):
        try:
            import csv
            with open(report_path, newline="", encoding="utf-8-sig") as csvfile:
                all_rows = list(csv.DictReader(csvfile))
            total_pages = max(1, (len(all_rows) + per_page - 1) // per_page)
            page = min(page, total_pages)
            result_rows = all_rows[(page - 1) * per_page: page * per_page]
            for row in result_rows:
                row["image_url"] = url_for("dataset_image", filename=row.get("filename", ""))
            gallery = {"page": page, "per_page": per_page, "total_pages": total_pages, "total": len(all_rows)}
        except Exception:
            gallery = {"page": 1, "per_page": per_page, "total_pages": 1, "total": 0}
    else:
        gallery = None
    return render_template("dataset.html", stats=stats, analysis=analysis,
                           report_available=os.path.isfile(report_path), result_rows=result_rows, gallery=gallery)

@app.route("/dataset/image/<path:filename>")
def dataset_image(filename):
    """Serve an extracted dataset image safely for the prediction gallery."""
    extract_root = os.path.join(DATASET_FOLDER, "current")
    try:
        return send_from_directory(extract_root, filename)
    except (OSError, ValueError):
        abort(404)

@app.route("/dataset/report")
def dataset_report():
    report_path = os.path.join(DATASET_FOLDER, "bulk_prediction_report.csv")
    if not os.path.isfile(report_path):
        flash("Upload and analyze a dataset first.", "warning")
        return redirect(url_for("dataset"))
    from flask import send_file
    return send_file(report_path, as_attachment=True, download_name="pillguard_bulk_prediction_report.csv", mimetype="text/csv")

@app.route("/api/health")
def health():
    loaded = False; error = None
    if os.path.isfile(MODEL_PATH):
        try: load_model(); loaded = True
        except Exception as exc: error = str(exc)
    out = {"status": "ok", "model_connected": loaded}
    if error: out["error"] = error
    return jsonify(out)

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST": flash("Demo login submitted.", "success"); return redirect(url_for("home"))
    return render_template("login.html")
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST": flash("Demo account created.", "success"); return redirect(url_for("login"))
    return render_template("signup.html")
@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST": flash("Your message has been submitted.", "success"); return redirect(url_for("contact"))
    return render_template("contact.html")
@app.errorhandler(413)
def too_large(_):
    flash("Upload is too large. Dataset ZIP files can be up to 2 GB. If the browser resets, restart the Flask server and try again.", "danger"); return redirect(request.referrer or url_for("dataset"))

if __name__ == "__main__": app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
