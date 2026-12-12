# 🧘 Yoga Asana Classifier

A real-time yoga pose (asana) classifier that uses your webcam. It detects body landmarks with **MediaPipe Pose** and classifies the pose with a small **neural network** built using **TensorFlow / Keras**.

## ✨ Features

- Live webcam pose detection with skeleton overlay
- Real-time asana prediction with confidence percentage
- Easy to add your own asanas: record data, retrain, and run
- Lightweight model (two dense layers), fast enough for live use on a normal laptop

## 🧠 How It Works

1. **Pose detection** – MediaPipe Pose finds 33 body landmarks in each webcam frame.
2. **Feature extraction** – Each landmark's `(x, y)` is taken relative to the nose (landmark 0), giving **66 features** per frame (33 landmarks × 2 coordinates).
3. **Classification** – A feed-forward neural network predicts which asana is being performed:

   ```
   Input (66) → Dense(128, tanh) → Dense(64, tanh) → Dense(N classes, softmax)
   ```

   Trained with the `rmsprop` optimizer and `categorical_crossentropy` loss for 80 epochs.
4. **Output** – The predicted asana name and confidence are drawn on the video feed.

## 📁 Project Structure

```
Yoga-Asana-Classifier/
├── camera_test.py        # Checks that the webcam works
├── mediapipe_test.py     # Checks that MediaPipe is installed and working
├── pose_test.py          # Live pose skeleton preview (no classification)
├── data_collection.py    # Records pose samples for one asana and saves a .npy file
├── data_training.py      # Trains the model on all .npy files, saves model.h5 and labels.npy
├── inference.py          # Runs live asana classification from the webcam
├── model.h5              # Trained Keras model
├── labels.npy            # Class names used by the model
├── poojasan.npy          # Collected data: Poojasan (80 samples × 66 features)
├── pragyasan.npy         # Collected data: Pragyasan (80 samples × 66 features)
├── tadasan.npy           # Collected data: Tadasan (80 samples × 66 features)
├── relax pose.npy        # Collected data: Relax pose (80 samples × 66 features)
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

## 🧾 Asanas

| Asana | Data file |
| --- | --- |
| Poojasan | `poojasan.npy` |
| Pragyasan | `pragyasan.npy` |
| Tadasan | `tadasan.npy` |
| Relax pose | `relax pose.npy` |

> **Note:** the included `model.h5` / `labels.npy` were trained on Poojasan, Pragyasan and Tadasan. To include **Relax pose** as well, run `data_training.py` again (see [Training](#2-train-the-model)).

## ⚙️ Requirements

- Python 3.9 – 3.12 (recommended for `mediapipe==0.10.18`)
- A working webcam
- Dependencies from `requirements.txt`:
  - `tensorflow`
  - `keras`
  - `numpy`
  - `opencv-python`
  - `mediapipe==0.10.18`

## 🚀 Installation

```bash
# 1. Clone the repository
git clone https://github.com/Gitanjaliwagh17/Yoga-Asana-Classifier.git
cd Yoga-Asana-Classifier

# 2. (Optional) create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt
```

## ▶️ Usage

### 0. Test your setup (optional)

```bash
python camera_test.py       # webcam check
python mediapipe_test.py    # MediaPipe check
python pose_test.py         # live skeleton preview
```

Press **ESC** to close any of the camera windows.

### 1. Collect data for an asana

```bash
python data_collection.py
```

- Enter the name of the asana when prompted (for example `tadasan`).
- Stand so your **full body is visible** to the camera.
- The script records **80 samples** and saves them as `<asana-name>.npy`.
- Press **ESC** to stop early.

Repeat this for every asana you want to classify.

### 2. Train the model

```bash
python data_training.py
```

This loads every `.npy` data file in the folder (except `labels.npy`), trains the network, and saves:

- `model.h5` – the trained model
- `labels.npy` – the list of class names

### 3. Run live classification

```bash
python inference.py
```

The webcam window shows the skeleton, the predicted **Asana** and the **Confidence**. Press **ESC** to exit.

## 📝 Notes

- Make sure your whole body (especially hands and feet) is in the frame; otherwise the program shows *"Make Sure Full Body Is Visible"* and does not predict.
- `data_collection.py`, `camera_test.py` and `pose_test.py` use `cv2.CAP_DSHOW`, which is **Windows-specific**. On Linux/macOS, change `cv2.VideoCapture(0, cv2.CAP_DSHOW)` to `cv2.VideoCapture(0)`.
- Any `.npy` file placed in the project folder (other than `labels.npy`) is treated as a new class when you run `data_training.py`.
- For better accuracy, record samples with different distances, angles and lighting.

## 🛠️ Built With

- [MediaPipe](https://developers.google.com/mediapipe) – pose landmark detection
- [TensorFlow / Keras](https://www.tensorflow.org/) – neural network
- [OpenCV](https://opencv.org/) – webcam capture and display
- [NumPy](https://numpy.org/) – data handling
