import cv2
import numpy as np
from scipy.spatial import distance
import math

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(mouth):
    # mouth[0]: upper lip center, 
    # mouth[1]: lower lip center
    # mouth[2]: left corner, 
    # mouth[3]: right corner
    vertical_distance = distance.euclidean(mouth[0], mouth[1])  # Upper to lower lip
    horizontal_distance = distance.euclidean(mouth[2], mouth[3])  # Left to right corner
    mar = vertical_distance / horizontal_distance if horizontal_distance > 0 else 0
    return mar

def ear_to_kss(ear, min_ear=0.15, max_ear=0.30):
    kss = np.interp(ear, [max_ear, min_ear], [1, 9])
    return int(np.clip(round(kss), 1, 9))

def get_head_pose(landmarks, frame_shape):
    # 3D model points (generic face in mm)
    model_points = np.array([
        (0.0, 0.0, 0.0),         # Nose tip
        (0.0, -330.0, -65.0),    # Chin
        (-225.0, 170.0, -135.0), # Left eye left corner
        (225.0, 170.0, -135.0),  # Right eye right corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0)  # Right mouth corner
    ])
    
    # Corresponding 2D image points from MediaPipe landmarks
    image_points = np.array([
        (landmarks[1][0], landmarks[1][1]),     # Nose tip (landmark 1)
        (landmarks[152][0], landmarks[152][1]), # Chin (landmark 152)
        (landmarks[33][0], landmarks[33][1]),   # Left eye left (landmark 33)
        (landmarks[263][0], landmarks[263][1]), # Right eye right (landmark 263)
        (landmarks[61][0], landmarks[61][1]),   # Left mouth (landmark 61)
        (landmarks[291][0], landmarks[291][1])  # Right mouth (landmark 291)
    ], dtype="double")
    
    # Camera matrix (focal length ≈ frame width, center = frame center)
    focal_length = frame_shape[1]
    center = (frame_shape[1]/2, frame_shape[0]/2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    
    # Distortion coefficients (zero for webcam)
    dist_coeffs = np.zeros((4,1))
    
    # Solve PnP
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )
    
    # Get rotation matrix
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    # Decompose to Euler angles (pitch and yaw)
    sy = math.sqrt(rotation_matrix[0,0] * rotation_matrix[0,0] + rotation_matrix[1,0] * rotation_matrix[1,0])
    singular = sy < 1e-6
    
    if not singular:
        yaw = math.atan2(rotation_matrix[1,0], rotation_matrix[0,0])
        pitch = math.atan2(-rotation_matrix[2,0], sy)
    else:
        yaw = math.atan2(-rotation_matrix[1,2], rotation_matrix[1,1])
        pitch = math.atan2(-rotation_matrix[2,0], sy)
    
    # Convert radians to degrees
    pitch_deg = math.degrees(pitch)
    yaw_deg = math.degrees(yaw)
    
    return pitch_deg, yaw_deg