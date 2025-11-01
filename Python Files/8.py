import cv2 as cv
import matplotlib.pyplot as plt

def toRGB(img):
    return cv.cvtColor(img, cv.COLOR_BGR2RGB)

# ---------- Haar Cascade Face Detection ----------
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')
img = cv.imread('../Images/8.jpg')
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(gray, 1.1, 5)
for (x, y, w, h) in faces:
    cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

plt.imshow(toRGB(img))
plt.title(f"Faces Detected: {len(faces)}")
plt.axis('off')
plt.show()
print("Number of faces detected:", len(faces))
