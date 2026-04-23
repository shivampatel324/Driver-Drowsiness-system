import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Initialize Face Landmarker with the new API
base_options = python.BaseOptions(model_asset_path='C:\\Users\\ASUS\\OneDrive\\Desktop\\DMS\\DMS\\face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Mouth landmark indices for yawning detection (upper and lower lip)
MOUTH = [13, 14, 78, 308]  # Upper lip center, lower lip center, left corner, right corner