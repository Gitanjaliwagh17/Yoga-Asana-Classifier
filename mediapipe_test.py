import mediapipe as mp
import numpy as np

print("MediaPipe version:", mp.__version__)

print("Creating Pose...")

pose = mp.solutions.pose.Pose(
    static_image_mode=True,
    model_complexity=0,
    enable_segmentation=False
)

print("Pose created successfully.")

# Simple black test image
image = np.zeros((480, 640, 3), dtype=np.uint8)

print("Processing test image...")

result = pose.process(image)

print("Pose processing completed.")

if result.pose_landmarks:
    print("Landmarks detected.")
else:
    print("No landmarks detected.")

pose.close()

print("Test completed.")