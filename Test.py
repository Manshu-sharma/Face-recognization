from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import cv2
import numpy as np

# Face detection model
face_classifier = cv2.CascadeClassifier(
    r"C:\Users\Lenovo\Downloads\Facial-Expressions-Recognition-master\Facial-Expressions-Recognition-master\haarcascade_frontalface_default.xml"
)

# Load trained model
classifier = load_model(
    r"C:\Users\Lenovo\Downloads\Facial-Expressions-Recognition-master\Facial-Expressions-Recognition-master\Emotion_little_vgg.h5", compile=False
)

# Class labels (same as training)
class_labels = ['angry', 'happy', 'neutral', 'sad', 'surprise']

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))

        if roi_gray is not None:
            roi = roi_gray.astype('float32') / 255.0
            roi = np.expand_dims(roi, axis=-1)
            roi = np.expand_dims(roi, axis=0)   

            # Prediction
            preds = classifier.predict(roi, verbose=0)[0]
            label = class_labels[np.argmax(preds)]

            # Show label
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0), 2)
        else:
            cv2.putText(frame, 'No Face Found', (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)

    cv2.imshow('Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()