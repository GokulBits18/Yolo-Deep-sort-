#  Real-Time Multi-Object Detection and Tracking

A real-time computer vision application that performs **multi-object detection** using **YOLO11** and **YOLO26**, and **multi-object tracking** using **Deep SORT**. The system detects objects from a webcam or video stream, assigns unique IDs, and maintains those IDs across consecutive frames for robust real-time tracking.

---

##  Features

-  Real-time object detection
-  Multi-object tracking with persistent IDs
-  Webcam and video file support
-  Bounding box visualization
-  Class labels and confidence scores
-  Unique tracking ID for every object
-  Live FPS display
-  Deep SORT-based tracking
-  Supports both YOLO11 and YOLO26 models

---

##  Technologies Used

- Python
- OpenCV
- Ultralytics YOLO11
- Ultralytics YOLO26
- Deep SORT Realtime
- NumPy

---

##  Project Structure

```
YOLO-DeepSORT/
│
├── main.py
├── requirements.txt
├── README.md
├── outputs/
└── videos/
```

---

##  Installation

Clone the repository:

```bash
git clone https://github.com/your-username/YOLO-DeepSORT.git

cd YOLO-DeepSORT
```

Create a virtual environment:

```bash
python -m venv yolodeep
```

Activate the environment:

### Windows

```bash
.\yolodeep\Scripts\activate
```

Install dependencies:

```bash
pip install -U ultralytics
pip install deep-sort-realtime
pip install opencv-python
pip install torch torchvision
```

Or install from requirements:

```bash
pip install -r requirements.txt
```

---

## Run the Project

```bash
python main.py
```

Press **Q** to quit.

---

##  Supported YOLO Models

This project supports both **YOLO11** and **YOLO26**.

### YOLO11

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
```

### YOLO26

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
```

Simply replace the model name to switch between YOLO versions.

---

##  How It Works

1. Capture frames from a webcam or video.
2. Detect objects using YOLO11 or YOLO26.
3. Filter detections using a confidence threshold.
4. Pass detections to Deep SORT.
5. Assign and maintain unique tracking IDs.
6. Draw bounding boxes, labels, and IDs.
7. Display FPS and show the processed video.

---

##  Output

The application displays:

- Bounding boxes
- Object class names
- Confidence scores
- Tracking IDs
- FPS

Example:

```
Person  ID:1
Car     ID:2
Dog     ID:3

FPS: 42
```

---

##  Applications

- Smart Surveillance
- Traffic Monitoring
- Crowd Analysis
- Retail Analytics
- Smart City Solutions
- Vehicle Tracking
- Person Tracking
- Sports Analytics
- Industrial Monitoring

---

##  Future Improvements

- Object counting
- Line crossing detection
- Speed estimation
- Zone-based monitoring
- Custom YOLO model support
- Streamlit/FastAPI dashboard
- Video recording and export

---

##  Author

**Gokul**

If you found this project useful, consider giving it a ⭐ on GitHub.
