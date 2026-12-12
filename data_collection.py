import mediapipe as mp
import numpy as np
import cv2


def inFrame(lst):
    if (
        lst[28].visibility > 0.6
        and lst[27].visibility > 0.6
        and lst[15].visibility > 0.6
        and lst[16].visibility > 0.6
    ):
        return True

    return False


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera could not be opened.")
    exit()

name = input("Enter the name of the Asana: ")

holistic = mp.solutions.pose
holis = holistic.Pose(
    static_image_mode=False,
    model_complexity=0,
    enable_segmentation=False
)

drawing = mp.solutions.drawing_utils

X = []
data_size = 0

print("Starting data collection...")
print("Make sure your full body is visible.")
print("Press ESC to stop.")

while True:

    lst = []

    ret, frm = cap.read()

    if not ret:
        print("Could not read camera frame.")
        break

    frm = cv2.flip(frm, 1)

    rgb_frame = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False

    res = holis.process(rgb_frame)

    rgb_frame.flags.writeable = True

    if res.pose_landmarks and inFrame(res.pose_landmarks.landmark):

        for i in res.pose_landmarks.landmark:
            lst.append(
                i.x - res.pose_landmarks.landmark[0].x
            )
            lst.append(
                i.y - res.pose_landmarks.landmark[0].y
            )

        X.append(lst)
        data_size += 1

    else:
        cv2.putText(
            frm,
            "Make Sure Full body visible",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    drawing.draw_landmarks(
        frm,
        res.pose_landmarks,
        holistic.POSE_CONNECTIONS
    )

    cv2.putText(
        frm,
        f"Samples: {data_size}/80",
        (50, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Data Collection", frm)

    if cv2.waitKey(1) & 0xFF == 27 or data_size >= 80:
        break


cap.release()
holis.close()
cv2.destroyAllWindows()

X = np.array(X)

np.save(f"{name}.npy", X)

print()
print("Data collection completed!")
print("Asana:", name)
print("Dataset shape:", X.shape)
print(f"Saved as: {name}.npy")