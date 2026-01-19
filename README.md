# Real-Time Face Mask and Emotion Detection

This project detects both **face masks** and **facial emotions** in real-time using your webcam. It highlights faces with rectangles, shows **green/red** boxes for mask status, and labels the detected **emotion** above the face.

## Features

- Real-time face detection using Haarcascade
- Mask detection (Mask / No Mask) using a pre-trained Keras model
- Emotion recognition (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- Unified display of mask status and emotion label
- Works on CPU without GPU

## Demo

![Demo](demo_image.gif)  <!-- optional gif of your webcam running -->

## Requirements

- Python 3.9+
- TensorFlow / Keras
- OpenCV
- NumPy

Install dependencies:
```bash
pip install tensorflow opencv-python numpy
