# Dyslexia Screening Web Application

A lightweight, webcam-based eye-tracking web application for non-invasive dyslexia screening. Built with **Flask** and **WebGazer.js**, this prototype measures reading fluency by extracting spatial-temporal gaze metrics (fixation duration, regressions, reading rate, and saccade velocity) while a user reads on screen.

---

## Architecture & How It Works

The screening pipeline processes eye movements through six key stages:

```
[Webcam Feed] 
      │
      ▼
[9-Point Calibration] ──► WebGazer.js maps facial feature landmarks to viewport (x, y) coordinates
      │
      ▼
[Gaze Fixation Tracking] ──► I-DT algorithm groups raw gaze points into fixations (≥100ms within 90px)
      │
      ▼
[Line-Mapping Geometry] ──► Range.getClientRects() maps fixations to visual text lines
      │
      ▼
[Backend Risk Scoring] ──► Weighted model evaluates regressions, duration, rate & velocity
      │
      ▼
[Scanpath Visual Output] ──► Interactive SVG overlay renders duration-scaled circles & directed saccade arrows
```

1. **Webcam Feed & Calibration**: WebGazer.js accesses the user's camera and runs a 9-point interactive calibration overlay to correlate face mesh predictions with screen coordinates.
2. **Fixation Filtering (I-DT Algorithm)**: Raw predictions are filtered in real-time. Consecutive gaze points staying within $90\text{px}$ for $\ge 100\text{ms}$ are aggregated into a single fixation event `{x, y, startTime, duration}`.
3. **Geometric Line Mapping**: Using `Range.getClientRects()` on DOM text nodes, the application computes bounding boxes for each visual row of text and maps fixations to visual lines (with an expanded $80\text{px}$ vertical / $50\text{px}$ horizontal margin).
4. **Backend Dyslexia Risk Model**: Captured metrics are submitted to the Flask backend, where `score_reading_metrics()` applies a weighted evaluation model across:
   - **Regression Ratio** (proportion of backward re-reading movements)
   - **Average Fixation Duration** (short/erratic or prolonged decoding pauses)
   - **Fixation Rate** (fixations per second)
   - **Saccade Velocity** (average eye movement speed in px/ms)
5. **Scanpath Visualization**: An SVG overlay renders chronological fixation circles (scaled by duration) connected by directed saccade arrows directly over `#reading-text`.

---

## Tech Stack

* **Frontend**: HTML5, Vanilla CSS3, SVG (Scanpath rendering), JavaScript (ES6)
* **Eye Tracking Engine**: [WebGazer.js](https://webgazer.cs.brown.edu/) (via CDN with MediaPipe FaceMesh)
* **Backend Framework**: Python 3.10+, Flask
* **Math & Scientific Computing**: NumPy, SciPy
* **Testing & CI**: Pytest, Flake8, GitHub Actions CI

---

## Local Setup & Installation

### Prerequisites
* Python 3.10 or higher
* A working webcam and a modern browser (Chrome, Firefox, Safari, Edge)

### 1. Clone the Repository
```bash
git clone https://github.com/josithaa-joseph/dyslexia-detector.git
cd dyslexia-detector
```

### 2. Set Up Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt -r requirements-dev.txt
```

### 4. Run the Application
```bash
python app.py
```

Open your browser and navigate to:
👉 **`http://localhost:5001`**

*(Note: WebGazer requires `localhost` or `HTTPS` for webcam access permissions).*

---

## Usage / Screening Flow

1. **Calibrate Webcam**:
   - Click **Calibrate Webcam**.
   - Look at each dot on the full-screen 9-point grid and click it 3 times.
   - Once complete, the live video preview automatically hides so it does not distract the reader.
2. **Start Reading**:
   - Click **Start Reading** when ready.
   - Read the paragraph displayed in `#reading-text` naturally.
3. **Stop & Analyze**:
   - Click **Stop & Analyze** when finished reading.
   - Gaze recording stops and metrics are evaluated instantly.
4. **Review Scanpath & Risk Metrics**:
   - Inspect the **Dyslexia Risk Score** and personalized recommendation.
   - View the detailed **Reading Pattern Breakdown** (Fixations, Regressions, Ratio, Duration, Rate, Velocity).
   - Study the interactive **Scanpath Overlay** rendered directly over the text paragraph.
5. **Multi-Try Session**:
   - Click **Start Reading (Try Again)** to run additional reading tests under the same calibration session without needing to recalibrate every time.

---

## Running Tests

Execute the automated test suite with `pytest`:

```bash
python -m pytest tests/
```

This runs 17 unit and route integration tests covering:
- Baseline & mock regression analysis
- Metric-based risk score calculations
- Low-risk, high-risk, and edge-case payload validation
- HTTP 400 Bad Request error handling for missing keys or zero fixations

---

## Standalone Test Page

A standalone HTML test page is included for isolated testing of the WebGazer integration and metric algorithms without running the full Flask backend:

Open **`static/gaze-test.html`** in your browser via the local server:
👉 **`http://localhost:5001/static/gaze-test.html`**
