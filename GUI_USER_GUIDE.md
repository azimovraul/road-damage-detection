# Road Damage Detection System — Complete GUI User Guide

Welcome! This guide shows you how to use the **Road Damage Detection System** entirely through a visual **web browser interface** (no programming, no code, and no command-line expertise needed).

---

## What This App Does

You give the app a photo of a road from your computer, and the built-in AI scans the pavement for damage **100% locally on your own computer** (nothing is uploaded to the internet). Within a fraction of a second, it gives you either:

1. **An annotated image** — your road photo with colored boxes and labels drawn directly over any detected damage (great for visual inspection and reports), or
2. **A structured list of findings** — exact damage names, confidence scores, and box locations (great if you want numbers to log or inspect).

### The 4 Types of Road Damage Detected

Every box drawn by the app uses a specific color so you can tell damage types apart at a glance:

| Label in App | Plain-English Meaning | Box Color |
|---|---|---|
| `longitudinal_crack` | A crack running **along** the road (parallel to the lane / wheel path) | **Blue** |
| `transverse_crack` | A crack running **across** the road (perpendicular to the lane) | **Yellow / Amber** |
| `alligator_crack` | A **web or grid** of interconnected cracks (looks like crocodile skin) | **Red** |
| `pothole` | A **hole or sunken cavity** in the road surface | **Green** |

> [!NOTE]
> If the road looks clean (or contains only intact lane paint, manhole covers, or shadows that do not resemble damage), the app returns **0 boxes** and leaves the photo unmarked.

---

## Step 1: Start the App on Your Computer (1-Minute Setup)

Before opening the web interface in your browser, you need to turn on the local engine on your computer. You only have to paste **one single line** — no typing code.

1. Open Windows **File Explorer** and navigate to the project folder:
   `D:\AI projects\Object Detection System`
2. Click inside the **address bar** at the top of the File Explorer window (where the folder path is shown), type `powershell`, and press **Enter**.
   - A blue or dark window will open already pointing inside the project folder.
3. Copy this exact line, right-click inside the PowerShell window to paste it, and press **Enter**:

   ```powershell
   .\.venv\Scripts\uvicorn.exe road_damage.api:app --host 127.0.0.1 --port 8000
   ```

4. Wait **2–3 seconds**. You will know the app is ready when you see lines like this appear:

   ```text
   INFO:     Application startup complete.
   INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
   ```

> [!IMPORTANT]
> **Keep this window open while you use the app!** You can minimize it to the taskbar, but do **not** close it until you are finished — closing it turns the app off.

---

## Step 2: Open the Web Interface (GUI)

1. Open your favorite web browser (**Google Chrome**, **Microsoft Edge**, or **Firefox**).
2. Click the browser address bar, type or paste the following address, and press **Enter**:

   ```text
   http://127.0.0.1:8000/docs
   ```

3. You will see a clean white page titled **Road Damage Detection API** (powered by Swagger UI) with **four clickable colored bars**:

   | Color & Bar Name | What It Does in Plain English |
   |---|---|
   | Blue **`GET /health`** | Quick check: *"Is the app running and is the AI model loaded?"* |
   | Blue **`GET /model-info`** | Shows the loaded AI model name, sensitivity defaults, and the 4 damage names. |
   | Green **`POST /predict`** | Upload a road photo -> get back a **text/JSON summary** with coordinates and scores. |
   | Green **`POST /predict/annotated`** | Upload a road photo -> get back the **photo with colored boxes** drawn on it. |

### The Simple 3-Click Rhythm Used Everywhere on This Page

Every action on this page works the exact same way:
1. **Click the colored bar** to open (expand) its panel.
2. **Click `Try it out`** (located on the right side inside the opened panel).
3. *(If prompted, pick a photo)* -> **Click the wide blue `Execute` button**.

---

## Step 3: Verify the App Is Ready (`GET /health` & `GET /model-info`)

Before uploading your first photo, it takes 5 seconds to confirm everything loaded properly:

1. Click the blue **`GET /health`** bar to open it.
2. Click **`Try it out`** on the right.
3. Click the blue **`Execute`** button.
4. Scroll down slightly to the **Server response** box:
   - **Code `200`** with `"status": "ok"` and `"model_loaded": true` means everything is ready!
   - **Code `503`** with `"status": "unavailable"` means the AI model file (`artifacts/models/yolov8n_rdd2022.onnx`) is missing or could not load (see [Step 8](#step-8-file-limits-common-error-messages--troubleshooting)).

```json
{
  "status": "ok",
  "model_loaded": true,
  "backend": "onnx",
  "model_path": "artifacts\\models\\yolov8n_rdd2022.onnx",
  "detail": null
}
```

*(Optional)* You can do the same 3 clicks on **`GET /model-info`** to verify the active AI model (`yolov8n-rdd2022`), default sensitivity (`conf_threshold: 0.25`, `iou_threshold: 0.45`), and the 4 supported damage categories.

---

## Step 4: Detect Road Damage & See Colored Boxes (`POST /predict/annotated`)

> [!TIP]
> **Start here!** This is the easiest and most visual way to use the app.

1. Click the green **`POST /predict/annotated`** bar to expand it.
2. Click **`Try it out`** in the upper-right corner of that section.
3. You will now see three input rows:
   - **`conf`** *(optional — leave blank at first)*: Controls **how strict the AI is**.
     - Allowed range: `0.01` to `1.0`. Default when blank: `0.25`.
     - **Raise it** (for example, `0.45` or `0.60`) if you only want obvious, high-confidence damage and fewer false alarms.
     - **Lower it** (for example, `0.15`) if you want the AI to catch faint cracks or small potholes, accepting some extra guesses.
   - **`iou`** *(optional — leave blank)*: Controls **duplicate box merging**.
     - Allowed range: `0.05` to `1.0`. Default when blank: `0.45`.
     - Leave this blank unless overlapping boxes of the exact same damage type are appearing twice.
   - **`file`** *(required)*: Click **`Choose File`** and pick any road photo from your computer (`.jpg`, `.png`, `.bmp`, `.webp`, or `.tiff`).
4. Click the wide blue **`Execute`** button.
5. Scroll down to **Responses -> Server response (Code 200)**:
   - Under **Response body**, your uploaded road photo appears right inside the browser with colored boxes and confidence scores drawn around each detected damage!
   - Click **`Download file`** underneath the image preview if you want to save the annotated PNG picture to your Downloads folder.
   - Look right below the image at **Response headers** for two quick summary lines:
     - `x-detection-count`: total number of damage boxes found on the photo (e.g., `1`, `4`, or `0`).
     - `x-inference-time-ms`: how long the AI took to inspect the photo in milliseconds (typically ~25–40 ms on CPU).

### What the Output Images Look Like

Here are real examples produced by this app:

| `alligator_crack` (Red box) | `transverse_crack` (Yellow boxes) | `pothole` (Green box) |
| :---: | :---: | :---: |
| ![Alligator crack example](examples/output/alligator_crack_China_MotorBike_000075_annotated.png) | ![Transverse crack example](examples/output/transverse_crack_China_MotorBike_000077_annotated.png) | ![Pothole example](examples/output/pothole_China_MotorBike_000078_annotated.png) |

---

## Step 5: Get Detailed Numbers & Locations (`POST /predict`)

Use **`POST /predict`** when you want text data (dimensions, exact box coordinates, and scores) instead of—or in addition to—the marked-up picture.

1. Click the green **`POST /predict`** bar (and collapse `POST /predict/annotated` if you want less scrolling).
2. Click **`Try it out`**.
3. Leave `conf` and `iou` blank (or set your preferred `conf`, e.g., `0.40`).
4. Click **`Choose File`** next to `file` and select your road photo.
5. Click **`Execute`**.
6. Scroll down to **Response body** (`Code 200`). You can click **`Copy`** (clipboard icon) or **`Download`** in the bottom-right corner of the text box to save the result as a `.json` file.

### How to Read the Result (Plain-English Breakdown)

Here is a real example output from `examples/output/longitudinal_crack_China_MotorBike_000076_prediction.json`:

```json
{
  "image_width": 512,
  "image_height": 512,
  "inference_time_ms": 30.023,
  "detections": [
    {
      "class_id": 2,
      "class_name": "alligator_crack",
      "confidence": 0.753509,
      "bbox_xyxy": [3, 341, 201, 406]
    },
    {
      "class_id": 0,
      "class_name": "longitudinal_crack",
      "confidence": 0.67746,
      "bbox_xyxy": [13, 214, 512, 347]
    }
  ]
}
```

What each line means:
- **`image_width` / `image_height`**: Size of your photo in pixels (`512 × 512` here).
- **`inference_time_ms`**: How fast the AI processed the photo (`30.023` milliseconds ≈ `0.03` seconds).
- **`detections`**: A list of all road damages found. If this reads `"detections": []`, no damage was detected!
  - **`class_id`** & **`class_name`**: Damage number (`0`–`3`) and readable name (`alligator_crack`, `longitudinal_crack`, etc.).
  - **`confidence`**: How sure the AI is, from `0.0` to `1.0`. Think of it as a percentage: `0.753509` = **75.4% confident**.
  - **`bbox_xyxy`**: `[left, top, right, bottom]` — the 4 pixel edges of the rectangle around the damage, measured from the **top-left corner** `(0, 0)` of your photo:

```text
(0, 0) ──────────────────────────► X (left -> right, up to image_width)
  │
  │    (left, top) ┌────────────────┐
  │                │  Road Damage   │
  │                └────────────────┘ (right, bottom)
  ▼
  Y (top -> bottom, up to image_height)
```

---

## Step 6: Try It Immediately with Built-In Sample Photos

You do not even need your own road photos to test the app! Five ready-to-use test photos are already saved inside `D:\AI projects\Object Detection System\examples\input\`:

| Sample File in `examples/input/` | What Is Inside the Photo | Expected Result (Default Settings) |
|---|---|---|
| `longitudinal_crack_China_MotorBike_000076.jpg` | Asphalt cracks including longitudinal & alligator cracking | **4 detections** (`alligator_crack`, 2× `longitudinal_crack`, `transverse_crack`) |
| `transverse_crack_China_MotorBike_000077.jpg` | Two clear horizontal cracks across the pavement | **2 detections** (`transverse_crack`: `0.79` & `0.70`) |
| `alligator_crack_China_MotorBike_000075.jpg` | Large patch of interconnected fatigue cracks | **1 detection** (`alligator_crack`: `0.88`) |
| `pothole_China_MotorBike_000078.jpg` | Street view with a localized pothole on the lane | **1 detection** (`pothole`: `0.61`) |
| `no_detection_China_MotorBike_000366.jpg` | Clean road with a bicycle, lane markings, and car wheel | **0 detections** (`detections: []`, zero false alarms) |

You can compare your browser output against the pre-saved reference outputs in `examples/output/`.

---

## Step 7: Changing Default Settings Without Coding (`.env` File)

Every time you use Swagger UI without filling in `conf` or `iou`, the app reads its defaults from a plain text file named **`.env`** inside `D:\AI projects\Object Detection System`.

1. Make sure the app is stopped (see [Step 10](#step-10-stopping-the-app--plain-english-glossary)).
2. Right-click **`.env`** in File Explorer -> choose **Open with -> Notepad**.
   *(If you only see `.env.example` and not `.env`, make a copy of `.env.example` and rename it to `.env`.)*
3. You will see lines like:

   ```ini
   ROAD_DAMAGE_MODEL_PATH=artifacts/models/yolov8n_rdd2022.onnx
   ROAD_DAMAGE_BACKEND=onnx
   ROAD_DAMAGE_IMGSZ=640
   ROAD_DAMAGE_CONF_THRESHOLD=0.25
   ROAD_DAMAGE_IOU_THRESHOLD=0.45
   ROAD_DAMAGE_MAX_FILE_SIZE_MB=10
   ROAD_DAMAGE_MAX_IMAGE_PIXELS=25000000
   ROAD_DAMAGE_DEVICE=cpu
   ROAD_DAMAGE_MODEL_NAME=yolov8n-rdd2022
   ROAD_DAMAGE_MODEL_VERSION=0.1.0
   ```

4. Useful settings you can safely change:
   - **`ROAD_DAMAGE_CONF_THRESHOLD`**: Default sensitivity (`0.25`). Change to `0.40` if you want stricter detections across all uploads.
   - **`ROAD_DAMAGE_IOU_THRESHOLD`**: Default box overlap threshold (`0.45`).
   - **`ROAD_DAMAGE_MAX_FILE_SIZE_MB`**: Maximum upload file size in megabytes (`10` by default). Increase if you regularly upload huge DSLR photos.
   - **`ROAD_DAMAGE_MAX_IMAGE_PIXELS`**: Maximum total image pixels (`25000000` = 25 megapixels by default).

> [!WARNING]
> Do **not** change `ROAD_DAMAGE_MODEL_PATH`, `ROAD_DAMAGE_BACKEND`, or `ROAD_DAMAGE_IMGSZ` unless you have specifically replaced the model file, or the app will not start properly.

5. Save the file in Notepad (**Ctrl + S**) and start the app again (Step 1).

---

## Step 8: File Limits, Common Error Messages & Troubleshooting

### Built-In Safety Limits

- **Maximum file size**: **10 MB** per uploaded photo.
- **Maximum image resolution**: **25,000,000 pixels (25 MP)** (for example, `5000 × 5000`).
- **Supported formats**: Standard image files (**JPEG / `.jpg`**, **PNG**, **BMP**, **WEBP**, **TIFF**). PDFs, videos, Word docs, and renamed text files are rejected.
- **One photo per request**: Upload one image at a time in Swagger UI.

### Troubleshooting Table

| What You See | What Happened (Plain English) | How to Fix It |
|---|---|---|
| Browser says **"This site can't be reached"** or **"Unable to connect"** | The background PowerShell app window is closed or wasn't started yet. | Repeat **Step 1** and keep the PowerShell window open. |
| **Code `400`** — `"Uploaded file is empty."` | You selected a `0`-byte empty file. | Pick a real photo file with content. |
| **Code `400`** — `"Unsupported or corrupted image file."` / `"Corrupted or unreadable image data."` | The file is damaged, not an image (e.g., a video or PDF), or uses an unsupported format. | Convert or save the photo as a standard `.jpg` or `.png` and try again. |
| **Code `400`** — `"Image resolution ... exceeds maximum allowed 25000000 pixels."` | The image dimensions are over 25 megapixels (e.g., an ultra-high-res camera panorama). | Resize the image to a smaller resolution (e.g., 1080p or 4K) before uploading. |
| **Code `413`** — `"Uploaded file exceeds maximum allowed size of 10 MB."` | Your photo file size is bigger than 10 MB. | Compress the JPEG slightly, resize it, or raise `ROAD_DAMAGE_MAX_FILE_SIZE_MB` in `.env`. |
| **Code `422`** — Validation error in Swagger UI | Either you forgot to choose a file before clicking `Execute`, or you typed an out-of-range value into `conf` (`0.01–1.0`) or `iou` (`0.05–1.0`). | Make sure a file is selected next to `file`, and clear `conf`/`iou` or enter valid numbers. |
| **Code `503`** — `"Model load failed..."` or `"Model is not loaded."` | The ONNX model file is missing from `artifacts/models/yolov8n_rdd2022.onnx`. | Check that `artifacts\models\yolov8n_rdd2022.onnx` exists in the project folder. |
| **Code `500`** — `"Internal server error"` | Something unexpected happened inside the app while processing the request. | Restart the PowerShell window (Step 1) and test with a sample image from `examples/input/`. |

---

## Step 9: Tips for Best Results & Honest Limitations

### How to Get the Most Accurate Detections
- **Clear daylight street views work best**: Dashcam, smartphone, or handheld photos showing the asphalt clearly.
- **Avoid heavy motion blur or severe darkness**: Blurry night frames or glare hide fine cracks.
- **Keep the road surface prominent**: Photos zoomed mostly on the sky or trees leave fewer pixels for pavement damage.

### Known Limitations to Keep in Mind
- **Very small or clustered potholes can be missed**: On the hold-out test evaluation, the AI achieved **`0.6611` mAP@0.5** overall (`0.7859` on `transverse_crack`, `0.7433` on `alligator_crack`, `0.6543` on `longitudinal_crack`), while **`pothole` recall was lower (`0.3698`)** because small distant potholes occupy tiny pixel areas and closely packed potholes are sometimes grouped into a single larger box.
- **Shadows & pavement patches can cause occasional false alarms**: Dark tree/car shadows, tar repair seams, and rough asphalt textures can occasionally be mistaken for cracks or potholes.
- **Regional road styles**: The model was trained on street-level images from **Czechia**, **China**, and **India** (from the RDD2022 dataset). Unseen environments such as snow-covered roads or aerial drone shots are outside the training set.

---

## Step 10: Stopping the App & Plain-English Glossary

### How to Stop the App Safely
When you are done:
1. Close the browser tab (`http://127.0.0.1:8000/docs`).
2. Click the PowerShell window from Step 1 and press **`Ctrl + C`** (or simply click the **`X`** button to close that window).

### Beginner Glossary

- **`127.0.0.1` / `localhost`**: A special address that always means *"this very computer you are sitting at."* Nothing leaves your PC.
- **Port (`8000`)**: Think of it as the door number on your computer where this app listens for your browser.
- **Swagger UI (`/docs`)**: The automatic interactive webpage built into the app that lets you upload photos and inspect answers with mouse clicks instead of code.
- **Endpoint**: One of the clickable colored bars (`GET /health`, `POST /predict`, etc.) representing a specific action the app can perform.
- **Confidence (`conf`)**: How sure the AI is about a box (`0.25` = 25%, `0.85` = 85%).
- **IoU (`iou`)**: *Intersection over Union* — a measure of how much two boxes overlap, used behind the scenes to avoid drawing duplicate boxes over the same crack.
- **Bounding Box (`bbox_xyxy`)**: The colored rectangle drawn around a detected crack or pothole, described by its `[left, top, right, bottom]` pixel edges.
- **JSON**: A clean, structured text format used by `POST /predict` to list numbers and labels.
- **PNG**: A standard lossless image format returned by `POST /predict/annotated` with the colored boxes drawn on top.
- **HTTP `200`**: Web language for *"Success! Everything worked."*
