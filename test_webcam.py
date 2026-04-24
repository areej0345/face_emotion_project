import cv2
import numpy as np
from tensorflow.keras.models import load_model

# 1. Trained Model ko load karein (ensure karein file folder mein ho)
try:
    model = load_model('emotion_model.h5')
    print("Model successfully load ho gaya!")
except:
    print("Error: 'emotion_model.h5' file nahi mili. Pehle training khatam karein.")
    exit()

# 2. Face Detector (Haar Cascade) load karein
face_haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 3. Emotions ki sahi list (FER-2013 ke standard order ke mutabiq)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# 4. Webcam shuru karein
cap = cv2.VideoCapture(0)

print("Webcam shuru ho raha hai... Band karne ke liye keyboard se 'q' dabayein.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera nahi mil raha...")
        break
        
    # Image ko grayscale mein badalna (kyunke model gray images par train hua hai)
    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Chehra dhoondna
    faces_detected = face_haar_cascade.detectMultiScale(gray_img, 1.32, 5)
    
    for (x, y, w, h) in faces_detected:
        # Chehre ke gird box banana
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), thickness=2)
        
        # Chehre ka hissa kaatna (ROI - Region of Interest)
        roi_gray = gray_img[y:y+w, x:x+h] 
        roi_gray = cv2.resize(roi_gray, (48, 48)) 
        
        # --- ERROR FIX: Image ko model ke liye tayyar karna ---
        img_pixels = np.array(roi_gray).astype('float32') # Pehle float32 mein badla
        img_pixels = np.expand_dims(img_pixels, axis=0)   # Batch dimension add kiya
        img_pixels = np.expand_dims(img_pixels, axis=-1)  # Channel dimension add kiya
        img_pixels /= 255.0                               # Ab 0 aur 1 ke darmiyan normalize kiya
        
        # Prediction lena
        predictions = model.predict(img_pixels)
        max_index = np.argmax(predictions[0])
        predicted_emotion = emotion_labels[max_index]
        
        # Screen par Result likhna
        cv2.putText(frame, predicted_emotion, (int(x), int(y-10)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Window dikhana
    cv2.imshow('Facial Emotion Recognition - Real Time', frame)

    # 'q' dabane se band ho jaye
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Sab kuch band karna
cap.release()
cv2.destroyAllWindows()