import cv2
import numpy as np
import tensorflow as tf
from collections import deque

# Load models
print("Loading models...")
emotion_model = tf.keras.models.load_model('emotion_model_best.keras')
lstm_model    = tf.keras.models.load_model('lstm_attention_model.keras')
print("Models loaded!")

# Labelsth
emotion_labels   = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
attention_labels = ['Attentive', 'Confused', 'Distracted']
attention_colors = [(0,200,100), (0,165,255), (0,0,230)]

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Store last 10 emotion predictions for LSTM
emotion_buffer = deque(maxlen=10)
attention_status = "Waiting..."
attention_color  = (200, 200, 200)

cap = cv2.VideoCapture(0)
print("Webcam started! Press Q to quit.")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5, minSize=(30,30)
    )

    for (x, y, w, h) in faces:
        # Crop and preprocess face
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face.astype('float32') / 255.0
        face = face.reshape(1, 48, 48, 1)

        # Predict emotion
        emotion_pred = emotion_model.predict(face, verbose=0)[0]
        emotion_idx  = np.argmax(emotion_pred)
        emotion_text = emotion_labels[emotion_idx]
        emotion_conf = emotion_pred[emotion_idx] * 100

        # Add to buffer
        emotion_buffer.append(emotion_pred)

        # Every 10 frames run LSTM
        if len(emotion_buffer) == 10:
            seq = np.array(emotion_buffer).reshape(1, 10, 7)
            att_pred = lstm_model.predict(seq, verbose=0)[0]
            att_idx  = np.argmax(att_pred)
            attention_status = attention_labels[att_idx]
            attention_color  = attention_colors[att_idx]

        # Draw face box
        cv2.rectangle(frame, (x,y), (x+w, y+h), (150,100,255), 2)

        # Emotion label above face
        cv2.putText(frame, f'{emotion_text} ({emotion_conf:.0f}%)',
                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (150,100,255), 2)

        # Emotion bar chart on right side
        bar_x = frame.shape[1] - 180
        for i, (label, prob) in enumerate(zip(emotion_labels, emotion_pred)):
            bar_len = int(prob * 150)
            bar_y   = 40 + i * 35
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + bar_len, bar_y+18),
                          (150,100,255), -1)
            cv2.putText(frame, f'{label[:3]} {prob*100:.0f}%',
                        (bar_x - 80, bar_y+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

    # Attention status at top
    cv2.rectangle(frame, (0,0), (frame.shape[1], 38), (30,30,30), -1)
    cv2.putText(frame, f'Attention: {attention_status}',
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, attention_color, 2)

    cv2.imshow('Emotion & Attention Analyzer', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # Q or ESC key
        break
cap.release()
cv2.destroyAllWindows()
for i in range(5):
    cv2.waitKey(1)
import sys
sys.exit(0)