import cv2
import numpy as np
import mediapipe as mp
import time
import winsound  # Built-in Windows audio

from config import detector, LEFT_EYE, RIGHT_EYE, MOUTH
from utils import eye_aspect_ratio, mouth_aspect_ratio, ear_to_kss, get_head_pose

def detect_drowsiness(video_source=0):
    # Audio file paths (you'll need to add these WAV files to your project folder)
    # For winsound, you can use system sounds or WAV files
    ALARM_SOUND = "alarm.wav"  # For drowsiness/distraction alerts
    WARNING_SOUND = "warning.wav"  # For yawning warnings
    
    cap = cv2.VideoCapture(video_source)
    
    # Performance optimizations
    FRAME_SKIP = 1  
    PROCESS_WIDTH = 700  
    PROCESS_HEIGHT = 480
    
    EAR_THRESHOLD = 0.25
    MAR_THRESHOLD = 0.4
    CONSECUTIVE_FRAMES = 5
    
    counter = 0
    yawn_counter = 0
    alarm_on = False
    down_counter = 0
    sidewards_counter = 0
    frame_count = 0
    fps_frame_count = 0
    start_time = time.time()
    fps = 0
    
    # Audio control variables
    alarm_playing = False
    warning_playing = False
    last_alarm_time = 0
    last_warning_time = 0
    AUDIO_COOLDOWN = 3.0  # Seconds between audio alerts
    
    # Smoothing variables
    smoothed_ear = 0.25
    smoothed_mar = 0.0
    smoothed_pitch = 0.0
    smoothed_yaw = 0.0
    smoothed_kss = 5
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        fps_frame_count += 1
        
        # Calculate FPS
        current_time = time.time()
        if current_time - start_time > 1.0:  # Update FPS every second
            fps = fps_frame_count / (current_time - start_time)
            fps_frame_count = 0
            start_time = current_time
        
        # Skip frames for performance
        if frame_count % FRAME_SKIP != 0:
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Driver Drowsiness Monitoring", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue
        
        # Resize frame for processing (keep original for display)
        frame_height, frame_width = frame.shape[:2]
        if frame_width > PROCESS_WIDTH:
            process_frame = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT))
        else:
            process_frame = frame
        
        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(process_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        # Detect face landmarks
        detection_result = detector.detect(mp_image)
        
        if detection_result.face_landmarks:
            for face_landmarks in detection_result.face_landmarks:
                # Scale landmarks back to original frame size
                scale_x = frame.shape[1] / process_frame.shape[1]
                scale_y = frame.shape[0] / process_frame.shape[0]
                landmarks = np.array([(lm.x * process_frame.shape[1] * scale_x, lm.y * process_frame.shape[0] * scale_y) for lm in face_landmarks])
                
                # Get eye regions
                left_eye = landmarks[LEFT_EYE]
                right_eye = landmarks[RIGHT_EYE]
                
                # Get mouth region for yawning detection
                mouth = landmarks[MOUTH]
                
                # Calculate EAR
                ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

                # Calculate MAR for yawning detection
                mar = mouth_aspect_ratio(mouth)
                
                kss = ear_to_kss(ear)
                
                # Calculate head pose
                pitch, yaw = get_head_pose(landmarks, frame.shape)
                
                # Apply exponential moving average smoothing
                smoothing_factor = 0.7
                smoothed_ear = smoothing_factor * ear + (1 - smoothing_factor) * smoothed_ear
                smoothed_mar = smoothing_factor * mar + (1 - smoothing_factor) * smoothed_mar
                smoothed_pitch = smoothing_factor * pitch + (1 - smoothing_factor) * smoothed_pitch
                smoothed_yaw = smoothing_factor * yaw + (1 - smoothing_factor) * smoothed_yaw
                smoothed_kss = smoothing_factor * kss + (1 - smoothing_factor) * smoothed_kss
                                
                # Check head pose conditions
                if abs(smoothed_pitch) > 9:  # Head down (drowsy)
                    down_counter += 1
                else:
                    down_counter = 0
                
                if abs(smoothed_yaw) > 15:  # Head sidewards (distracted)
                    sidewards_counter += 1
                else:
                    sidewards_counter = 0
                
                # Check yawning condition
                if smoothed_mar > MAR_THRESHOLD:
                    yawn_counter += 1
                else:
                    yawn_counter = 0
                
                # Determine individual statuses
                h_status = "NORMAL"  # Head status
                s_status = "NORMAL"  # Sidewards status
                y_status = "NORMAL"  # Yawning status  
                e_status = "ALERT"   # Eye status
                
                alarm_on = False
                
                # Check head conditions
                if down_counter >= CONSECUTIVE_FRAMES:
                    h_status = "DROWSY (HEAD DOWN)"
                    alarm_on = True
                else:
                    h_status = "NORMAL"
                
                # Check sidewards condition
                if sidewards_counter >= CONSECUTIVE_FRAMES:
                    s_status = "DISTRACTED (HEAD SIDEWARDS)"
                    alarm_on = True
                else:
                    s_status = "NORMAL"
                
                # Check yawning condition
                if yawn_counter >= CONSECUTIVE_FRAMES:
                    y_status = "YAWNING"
                    alarm_on = True
                else:
                    y_status = "NORMAL"
                
                # Check eye condition
                if smoothed_ear < EAR_THRESHOLD:
                    counter += 1
                    if counter >= CONSECUTIVE_FRAMES:
                        e_status = "DROWSY (EYES)"
                        alarm_on = True
                    else:
                        e_status = "CLOSING"
                else:
                    counter = 0
                    e_status = "ALERT"
                
                # Set overall status and color based on most severe condition
                if "DROWSY" in h_status or "DROWSY" in e_status or "DISTRACTED" in s_status:
                    status = "DROWSY"
                    color = (0, 0, 255)  # Red
                elif y_status == "YAWNING":
                    status = "WARNING"
                    color = (255, 165, 0)  # Orange
                else:
                    status = "ALERT"
                    color = (0, 255, 0)  # Green
                
                # Audio warning logic
                current_time = time.time()
                
                # Stop playing if conditions are normal
                if status == "ALERT" and not ("DROWSY" in h_status or "DROWSY" in e_status or "DISTRACTED" in s_status):
                    if alarm_playing:
                        winsound.PlaySound(None, winsound.SND_ASYNC)  # Stop sound
                        alarm_playing = False
                    if warning_playing:
                        winsound.PlaySound(None, winsound.SND_ASYNC)  # Stop sound
                        warning_playing = False
                
                # Play alarm for serious conditions (drowsiness/distraction)
                elif ("DROWSY" in h_status or "DROWSY" in e_status or "DISTRACTED" in s_status):
                    if not alarm_playing and (current_time - last_alarm_time) > AUDIO_COOLDOWN:
                        try:
                            winsound.PlaySound(ALARM_SOUND, winsound.SND_ASYNC | winsound.SND_LOOP)
                            alarm_playing = True
                            last_alarm_time = current_time
                        except:
                            # Fallback to system beep if file not found
                            winsound.Beep(800, 500)  # 800Hz for 500ms
                            alarm_playing = True
                            last_alarm_time = current_time
                
                # Play warning for yawning
                elif y_status == "YAWNING":
                    if not warning_playing and not alarm_playing and (current_time - last_warning_time) > AUDIO_COOLDOWN:
                        try:
                            winsound.PlaySound(WARNING_SOUND, winsound.SND_ASYNC | winsound.SND_LOOP)
                            warning_playing = True
                            last_warning_time = current_time
                        except:
                            # Fallback to system beep if file not found
                            winsound.Beep(600, 300)  # 600Hz for 300ms
                            warning_playing = True
                            last_warning_time = current_time
                
                # Draw eye contours
                cv2.polylines(frame, [left_eye.astype(np.int32)], True, (0, 255, 0), 2)
                cv2.polylines(frame, [right_eye.astype(np.int32)], True, (0, 255, 0), 2)
                
                # Draw mouth landmarks
                for point in mouth:
                    cv2.circle(frame, tuple(point.astype(int)), 2, (0, 255, 255), -1)  # Yellow dots
                
                # Draw eye centers for debugging
                left_eye_center = np.mean(left_eye, axis=0).astype(int)
                right_eye_center = np.mean(right_eye, axis=0).astype(int)
                cv2.circle(frame, tuple(left_eye_center), 5, (255, 0, 0), -1)
                cv2.circle(frame, tuple(right_eye_center), 5, (255, 0, 0), -1)
                cv2.putText(frame, f"EAR: {smoothed_ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Status: {status}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, f"Head: {h_status}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Side: {s_status}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Yawn: {y_status}", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Eyes: {e_status}", (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"KSS: {int(smoothed_kss)}", (10, 270),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"Pitch: {pitch:.2f}", (10, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Yaw: {yaw:.2f}", (10, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Driver Drowsiness Monitoring", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Stop any playing sounds
    winsound.PlaySound(None, winsound.SND_ASYNC)

if __name__ == "__main__":
    video_source = 0
    detect_drowsiness(video_source)