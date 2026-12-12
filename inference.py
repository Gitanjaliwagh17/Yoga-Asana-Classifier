import cv2
import numpy as np
import mediapipe as mp
from keras.models import load_model


def inFrame(lst):
    if (
        lst[28].visibility > 0.6
        and lst[27].visibility > 0.6
        and lst[15].visibility > 0.6
        and lst[16].visibility > 0.6
    ):
        return True
    return False


# Load trained model
model = load_model("model.h5")
label = np.load("labels.npy")

print("Model loaded successfully!")
print("Labels:", label)

# MediaPipe Pose
holistic = mp.solutions.pose
holis = holistic.Pose()
drawing = mp.solutions.drawing_utils

# Camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not available")
    exit()

print("Camera opened.")
print("Starting live prediction...")
print("Press ESC to exit.")

while True:

    lst = []

    ret, frm = cap.read()

    if not ret:
        print("Failed to read camera frame")
        break

    frm = cv2.flip(frm, 1)

    # Convert BGR → RGB
    rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)

    # Pose detection
    res = holis.process(rgb)

    # Prediction
    if res.pose_landmarks and inFrame(res.pose_landmarks.landmark):

        for i in res.pose_landmarks.landmark:
            lst.append(
                i.x - res.pose_landmarks.landmark[0].x
            )
            lst.append(
                i.y - res.pose_landmarks.landmark[0].y
            )

        lst = np.array(lst).reshape(1, -1)

        prediction = model.predict(lst, verbose=0)

        predicted_index = np.argmax(prediction)

        pred = label[predicted_index]

        confidence = prediction[0][predicted_index]

        # Display prediction
        cv2.putText(
            frm,
            f"Asana: {pred}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frm,
            f"Confidence: {confidence * 100:.1f}%",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frm,
            "Make Sure Full Body Is Visible",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # Draw skeleton
    drawing.draw_landmarks(
        frm,
        res.pose_landmarks,
        holistic.POSE_CONNECTIONS
    )

    cv2.imshow("Yoga Asana Classifier", frm)

    # ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()
holis.close()

print("Program finished.")