# Driver Drowsiness Monitoring System (DDMS)

A real-time computer vision system for detecting driver drowsiness using facial landmark analysis.

## Features

- **Eye Aspect Ratio (EAR) Detection**: Monitors eye openness to detect drowsiness
- **Mouth Aspect Ratio (MAR) Detection**: Monitors mouth opening to detect yawning
- **Karolinska Sleepiness Scale (KSS) Mapping**: Converts EAR values to standardized sleepiness levels (1-9)
- **Head Pose Estimation**: Detects head tilts (drowsiness) and turns (distraction)
- **Audio Warnings**: Provides audible alerts for drowsiness, distraction, and yawning
- **Real-time Visual Feedback**: Displays eye contours, mouth landmarks, EAR/MAR values, KSS scores, and head pose angles
- **Multi-source Video Support**: Works with webcam or IP camera streams
- **Status Alerts**: Provides clear alerts for drowsy, yawning, distracted, or alert states

## Audio System

The system includes audio warnings to alert drivers of dangerous conditions:

### Audio Files
- `alarm.wav`: Played for serious conditions (drowsiness/distraction)
- `warning.wav`: Played for yawning warnings

### Audio Behavior
- **Drowsiness/Distraction Alert**: Continuous alarm sound when head is down or turned sideways
- **Yawning Warning**: Intermittent warning sound for yawning detection
- **Cooldown Period**: 3-second minimum between audio alerts to prevent annoyance
- **Fallback**: System beeps if audio files are not found

### Creating Custom Audio
Run the included script to generate default audio files:
```bash
python create_audio.py
```

Or replace `alarm.wav` and `warning.wav` with your preferred WAV files.

## Requirements

- Python 3.7+
- Webcam or IP camera
- Recommended: CPU with at least 4 cores for optimal performance

## Installation

1. Clone or download the project files
2. Install the required libraries using:
   pip install opencv-python numpy scipy mediapipe
3. Ensure the `face_landmarker.task` model file is in the same directory as `ddms.py`

## Usage

### Basic Usage (Webcam)

```bash
python ddms.py
```

### IP Camera Usage

Modify the `video_source` in the script:
```python
video_source = "http://your-camera-ip:port/video"
```

### Controls

- Press `q` to quit the application

## How It Works

### Eye Detection
- Uses MediaPipe Face Landmarker to detect 478 facial landmarks
- Extracts eye contour points for left and right eyes
- Calculates Eye Aspect Ratio (EAR) using the formula:
  ```
  EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
  ```
- Maps EAR to KSS scale for standardized sleepiness measurement

### Mouth Detection
- Extracts mouth landmark points (upper lip, lower lip, corners)
- Calculates Mouth Aspect Ratio (MAR) using the formula:
  ```
  MAR = vertical_lip_distance / horizontal_mouth_width
  ```
- Detects yawning when MAR exceeds threshold for consecutive frames

### Head Pose Estimation
- Uses solvePnP with 3D face model points and 2D landmarks
- Estimates yaw (left/right turns), pitch (up/down tilts), and roll (head rotation)
- Detects drowsiness from downward head tilt (pitch > 15°)
- Detects distraction from side head turns (|yaw| > 20°)

### Detection Logic
- **Head Status**: NORMAL / DROWSY (HEAD DOWN) / DISTRACTED
- **Yawn Status**: NORMAL / YAWNING
- **Eye Status**: ALERT / CLOSING / DROWSY (EYES)
- **Overall Status**: ALERT (green) / WARNING (blue) / DROWSY (red)
- **Individual Monitoring**: Each condition is tracked and displayed separately

## Output Display

The system displays real-time information:
- EAR: Current eye aspect ratio
- MAR: Current mouth aspect ratio
- Status: Overall ALERT/DROWSY/WARNING status
- Head: Head position status (NORMAL/DROWSY/DISTRACTED)
- Yawn: Yawning detection status (NORMAL/YAWNING)
- Eyes: Eye status (ALERT/CLOSING/DROWSY)
- KSS: Sleepiness score (1-9)

## Warnings

- Requires clear facial visibility
- May be affected by glasses, lighting conditions, or extreme head angles
- Head pose estimation accuracy depends on camera calibration