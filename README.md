# 😊 Real-Time Face Emotion Recognition

A Deep Learning-based Face Emotion Recognition system that detects human faces and predicts their emotions in real time using a webcam. The project uses a Convolutional Neural Network (CNN) built with TensorFlow and Keras.

## 📌 Project Overview

This project identifies human emotions from facial expressions using image processing and deep learning techniques.

It detects faces through OpenCV's Haar Cascade Classifier and predicts the corresponding emotion using a trained CNN model.

The system supports **7 different emotions**:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

## ✨ Features

- Real-time face detection using a webcam.
- Facial emotion recognition using a CNN model.
- Face detection using OpenCV Haar Cascade.
- Image preprocessing and normalization.
- Training with data augmentation.
- Model evaluation on test data.
- Displays predicted emotions directly on the webcam feed.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| OpenCV | Face detection and image processing |
| NumPy | Numerical operations |
| CNN | Emotion classification |

## 📂 Project Structure

```text
face_emotion_project/
│
├── emotion_model.h5       # Trained CNN model
├── train_model.py         # Model training script
├── evaluate.py            # Model evaluation script
├── test_webcam.py         # Real-time webcam testing
├── data/
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprise/
│   │
│   └── test/
│       ├── angry/
│       ├── disgust/
│       ├── fear/
│       ├── happy/
│       ├── neutral/
│       ├── sad/
│       └── surprise/
│
└── README.md
```

*Note: The data directory represents the required dataset structure and should be created locally. The dataset is not currently included in the repository.*

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/areej0345/face_emotion_project.git
```

### 2. Navigate to the Project Directory

```bash
cd face_emotion_project
```

### 3. Install Required Libraries

```bash
pip install tensorflow opencv-python numpy
```

## 🚀 How to Run

### Step 1: Train the Model

To train the CNN model using your training dataset:

```bash
python train_model.py
```

The model will be trained for 30 epochs and saved as:

```text
emotion_model.h5
```

### Step 2: Evaluate the Model

To evaluate the trained model on test data:

```bash
python evaluate.py
```

The script displays the final test accuracy and loss.

### Step 3: Run Real-Time Emotion Detection

To start emotion detection using your webcam:

```bash
python test_webcam.py
```

The webcam will open and the system will:

1. Detect faces in the video stream.
2. Extract facial regions.
3. Convert face images into grayscale.
4. Resize images to 48 × 48 pixels.
5. Predict the facial emotion.
6. Display the predicted emotion on the screen.

Press **Q** to exit the webcam window.

## 🧠 Model Architecture

This project uses a Convolutional Neural Network (CNN) for facial emotion classification.

The architecture includes:

- Convolutional layers (32, 64, and 128 filters).
- Batch Normalization.
- Max Pooling.
- Dropout layers to reduce overfitting.
- Fully Connected Dense Layer.
- Softmax output layer for 7 emotion classes.

### Model Configuration

| Parameter | Value |
|---|---|
| Input Image Size | 48 × 48 |
| Color Mode | Grayscale |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Batch Size | 64 |
| Epochs | 30 |
| Output Classes | 7 |

## 📊 Dataset

The model expects facial emotion images organized into separate folders for training and testing.

Each folder represents one of the seven emotion categories.

Images are resized to 48 × 48 pixels and normalized to a range of 0–1 before being passed to the CNN model.

Data augmentation techniques include:

- Rotation
- Width shifting
- Height shifting
- Shearing
- Zooming
- Horizontal flipping

## 🔮 Future Improvements

- Improve model accuracy through additional training and optimization.
- Develop a graphical user interface (GUI).
- Add emotion confidence scores.
- Support emotion detection from uploaded images and videos.
- Improve face detection under different lighting conditions.


---

⭐ If you find this project interesting, consider giving the repository a star!
