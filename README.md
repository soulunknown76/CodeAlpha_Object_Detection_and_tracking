# Real-Time Object Detection & Tracking System

![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)
![YOLO](https://img.shields.io/badge/YOLO-v8%20%2F%20v11-orange.svg)
![Tracker](https://img.shields.io/badge/Tracker-SORT%20%2F%20ByteTrack-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-purple.svg)

A clean, high-performance, and modular Python application for **real-time video object detection and multi-object tracking** built with **OpenCV**, **Ultralytics YOLOv8**, and custom **SORT (Simple Online and Realtime Tracking)** / **ByteTrack** algorithms.

---

## 📌 Key Features

- 📹 **Flexible Video Input Sources**:
  - Live webcam stream (`--source 0`).
  - Pre-recorded video files (`.mp4`, `.avi`, `--source path/to/video.mp4`).
  - Auto-generated synthetic demo video feed (`--source demo`) for instant testing without a hardware camera.
- 🎯 **Pre-Trained Deep Learning Object Detection**:
  - Powered by Ultralytics **YOLOv8 / YOLO11** trained on the COCO dataset (80 object classes: `person`, `car`, `bus`, `dog`, `bicycle`, etc.).
- 🔄 **Multi-Object Tracking (MOT)**:
  - **SORT Tracker**: Zero-dependency custom implementation utilizing a 7-state **Linear Kalman Filter** and the **Hungarian Algorithm** (`scipy.optimize.linear_sum_assignment`) based on Intersection-over-Union (IoU) matching.
  - **ByteTrack**: Integrated Ultralytics tracking backend.
  - **Dynamic Toggle**: Switch tracker algorithms live while the stream is running with a single hotkey press (`T`).
- 🎨 **State-of-the-Art Visual HUD & Annotations**:
  - Unique visual color assignment per tracked object ID.
  - Informative bounding box header tags: `ID: <track_id> | <class_name> <confidence>`.
  - Object trajectory center dots.
  - Live Heads-Up Display (HUD) displaying real-time FPS, total active object count, current tracker mode, and video source.
- ⌨️ **Interactive Stream Controls**:
  - `Q`: Quit application gracefully.
  - `P`: Pause / Resume video stream.
  - `S`: Capture high-resolution frame screenshot (`snapshot_frame_<N>.png`).
  - `T`: Switch between **SORT** and **ByteTrack** tracker modes.
- 💾 **Video Recording Capability**:
  - Export annotated tracked video files directly to disk (`--save --output output.mp4`).

---

## 🛠️ System Architecture

```mermaid
flowchart TD
    A[Video Input Stream<br/>Webcam / File / Demo] --> B[OpenCV VideoCapture]
    B --> C[YOLO Object Detector<br/>yolov8n.pt]
    C -->|Bounding Boxes & Scores| D{Select Tracker Mode}
    D -->|SORT Mode| E[Kalman Filter Trajectory Prediction]
    E --> F[IoU Matrix Calculation]
    F --> G[Hungarian Algorithm Matching]
    D -->|ByteTrack Mode| H[Ultralytics ByteTrack Pipeline]
    G --> I[Track State Update & ID Assignment]
    H --> I
    I --> J[OpenCV Annotation Engine<br/>HUD & Color Bounding Boxes]
    J --> K[Real-Time Window Display & MP4 Output Writer]
```

---

## 🧮 How the SORT Algorithm Works

The **SORT (Simple Online and Realtime Tracking)** algorithm tracks object identities across consecutive video frames:

1. **State Vector Representation**:
   Each object state $x$ is modeled as a 7-dimensional vector:
   $$x = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^T$$
   - $(u, v)$: Center pixel coordinates of the bounding box.
   - $s$: Scale / area of the bounding box ($w \times h$).
   - $r$: Aspect ratio ($w / h$, assumed constant).
   - $(\dot{u}, \dot{v}, \dot{s})$: Velocities along spatial dimensions.

2. **State Prediction (Kalman Filter)**:
   Advances existing object state predictions to the current frame:
   $$x_{k|k-1} = F x_{k-1|k-1}$$
   $$P_{k|k-1} = F P_{k-1|k-1} F^T + Q$$

3. **Data Association (Hungarian Algorithm)**:
   Constructs an Intersection-over-Union (IoU) cost matrix between predicted track positions and new YOLO detections:
   $$\text{Cost Matrix} = 1 - \text{IoU}(\text{Detections}, \text{Tracks})$$
   Matches detections to tracks using `scipy.optimize.linear_sum_assignment`. Matches with $\text{IoU} < \text{iou\_threshold}$ (default `0.3`) are rejected.

4. **State Update & Track Lifecycle**:
   - **Matched Tracks**: Updated with measurement $z = [u, v, s, r]^T$.
   - **Unmatched Detections**: Spawn new track instances.
   - **Unmatched Tracks**: Increment `time_since_update`. Tracks exceeding `max_age` (default 30 frames) are deleted.

---

## 📁 Repository Structure

```
object detection and tracking/
├── main.py               # Main CLI application entry point
├── detector_tracker.py   # Core frame processing pipeline & visual HUD engine
├── sort_tracker.py       # Standalone 7-State Kalman Filter + Hungarian SORT tracker
├── generate_demo.py      # Synthetic test video generator utility
├── test_tracking.py      # Automated unit tests for SORT algorithm & persistence
├── requirements.txt      # Python dependencies manifest
└── README.md             # Project documentation and guide
```

---

## 🚀 Installation & Setup Guide

### 1. Prerequisites
- **Python**: Version `3.10` or higher installed.
- **Git** (optional): For cloning the repository.

### 2. Set Up Virtual Environment

On **Windows (PowerShell)**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On **Linux / macOS**:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 Usage & CLI Reference

### Run Commands

#### 1. Live Webcam Feed
```bash
python main.py --source 0
```

#### 2. Synthetic Demo Video (Instant Test without Camera)
```bash
python main.py --source demo
```

#### 3. Custom Video File with Output Video Recording
```bash
python main.py --source path/to/input.mp4 --save --output tracked_output.mp4
```

#### 4. ByteTrack Mode with Custom Confidence Threshold
```bash
python main.py --source 0 --tracker bytetrack --conf 0.45
```

#### 5. Run Automated SORT Tracker Unit Tests
```bash
python test_tracking.py
```

---

## ⚙️ Command Line Options Reference

| Option | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| Video Source | `--source` | `0` | Input source: `0` for webcam, video path (e.g. `video.mp4`), or `demo`. |
| Model | `--model` | `yolov8n.pt` | Ultralytics YOLO model checkpoint (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`). |
| Tracker | `--tracker` | `sort` | Tracking algorithm: `sort` (custom Kalman) or `bytetrack`. |
| Confidence | `--conf` | `0.35` | Object detection confidence threshold (0.0 to 1.0). |
| Save Video | `--save` | `False` | Record annotated video to file. |
| Output File | `--output` | `output.mp4` | Output filename when `--save` is enabled. |
| Headless | `--headless` | `False` | Run in background without OpenCV GUI window (for server/automated testing). |
| Max Frames | `--max-frames` | `None` | Process up to N frames and exit (useful for automated testing). |

---

## 🎮 Interactive Keyboard Controls

When the video display window is open:

| Key | Action |
| :---: | :--- |
| **`Q`** | Quit application. |
| **`P`** | Pause / Resume video stream. |
| **`S`** | Save current annotated frame screenshot to disk (`snapshot_frame_<N>.png`). |
| **`T`** | Toggle tracking algorithm live between **SORT** and **ByteTrack**. |

---

## 🧪 Verification & Unit Testing

Run the included unit test suite to verify IoU matching accuracy and state persistence:

```bash
python test_tracking.py
```

**Expected Output**:
```text
[OK] test_iou_calculation passed.
[OK] test_sort_tracker_persistence passed (ID persistence verified for ID: 1.0).
[OK] All SORT tracker unit tests passed successfully!
```

---

## ❓ Troubleshooting & FAQ

<details>
<summary><b>1. Error: Could not open video input source: 0</b></summary>
<p>
Ensure your webcam is connected and not currently locked by another application (e.g., Zoom, Teams, Skype). Alternatively, run <code>python main.py --source demo</code> to test using the synthetic video generator.
</p>
</details>

<details>
<summary><b>2. Slow FPS on CPU</b></summary>
<p>
By default, <code>yolov8n.pt</code> (nano) is lightweight and optimized for CPU inference. If running on a GPU-enabled machine, PyTorch will automatically use CUDA acceleration for 60+ FPS processing.
</p>
</details>

<details>
<summary><b>3. Model download timeout</b></summary>
<p>
On the first run, YOLOv8 automatically downloads <code>yolov8n.pt</code> weights (~6 MB). If GitHub releases download fails due to network constraints, the system automatically retries or uses a cached local checkpoint.
</p>
</details>

---

## 📜 License

Distributed under the MIT License. Feel free to modify and use in academic or commercial projects.
