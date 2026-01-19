import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# -----------------------------
# Load face detector
# -----------------------------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# -----------------------------
# Load Mask Detection model
# -----------------------------
mask_model = load_model("mask_detector.h5")
mask_input_size = mask_model.input_shape[1:3]  # e.g., (128,128)

# -----------------------------
# Load Emotion Detection model
# -----------------------------
emotion_model = load_model("emotion_model.h5")  # pre-trained FER model
emotion_input_size = emotion_model.input_shape[1:3]  # e.g., (48,48)
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# -----------------------------
# Start webcam
# -----------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        # -----------------------------
        # Mask Detection
        # -----------------------------
        face_rgb = frame[y:y+h, x:x+w]
        face_mask = cv2.resize(face_rgb, mask_input_size)
        face_mask = face_mask / 255.0
        face_mask = np.expand_dims(face_mask, axis=0)

        mask_pred = mask_model.predict(face_mask)[0]
        if len(mask_pred) == 1:
            mask_prob = mask_pred[0]  # Sigmoid
        else:
            mask_prob = mask_pred[0]  # Softmax first element

        if mask_prob > 0.5:
            mask_label = "Mask"
            mask_color = (0, 255, 0)
        else:
            mask_label = "No Mask"
            mask_color = (0, 0, 255)

        # -----------------------------
        # Emotion Detection
        # -----------------------------
        face_gray = gray[y:y+h, x:x+w]
        face_emotion = cv2.resize(face_gray, emotion_input_size)
        face_emotion = face_emotion.astype("float") / 255.0
        face_emotion = img_to_array(face_emotion)
        face_emotion = np.expand_dims(face_emotion, axis=0)

        emotion_pred = emotion_model.predict(face_emotion)[0]
        emotion_label = emotion_labels[np.argmax(emotion_pred)]

        # -----------------------------
        # Draw rectangle and labels
        # -----------------------------
        cv2.rectangle(frame, (x, y), (x+w, y+h), mask_color, 2)
        cv2.putText(frame, f"{mask_label} | {emotion_label}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, mask_color, 2)

    # Show webcam feed
    cv2.imshow("Mask + Emotion Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
print("Webcam closed, program exited cleanly.")
