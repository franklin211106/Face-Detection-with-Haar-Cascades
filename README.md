# Face Detection using Haar Cascades with OpenCV and Matplotlib
# Name:FRANKLIN.F
# Reg.No:212224240041

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows
## program
```py

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# =========================
# PART 1: ROI SEGMENTATION
# =========================

image_path = 'WhatsApp Image 2026-10-24 at 3.32.56 PM.jpeg'

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found")
    raise SystemExit

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# ROI
roi = image[100:420, 200:550]

mask = np.zeros_like(image)
mask[100:420, 200:550] = roi

segmented = cv2.bitwise_and(image, mask)

plt.imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# =========================
# PART 2: EDGE DETECTION
# =========================

image = cv2.imread(image_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray, (5, 5), 0)

edges = cv2.Canny(blur, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

for c in contours:
    if cv2.contourArea(c) > 50:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Contour Detection")
plt.axis('off')
plt.show()


# =========================
# PART 3: OBJECT DETECTION
# =========================

config_file = 'deploy.prototxt'
weights_file = 'mobilenet_iter_73000.caffemodel'

if not hasattr(cv2.dnn, 'readNetFromCaffe'):
    print("OpenCV DNN Caffe function unavailable. Skipping Object Detection.")

elif not os.path.exists(config_file) or not os.path.exists(weights_file):
    print("Model files not found. Skipping Object Detection.")

else:
    net = cv2.dnn.readNetFromCaffe(config_file, weights_file)

    class_labels = {
        0:'background', 1:'aeroplane', 2:'bicycle', 3:'bird',
        4:'boat', 5:'bottle', 6:'bus', 7:'car', 8:'cat',
        9:'chair', 10:'cow', 11:'diningtable', 12:'dog',
        13:'horse', 14:'motorbike', 15:'person',
        16:'pottedplant', 17:'sheep', 18:'sofa',
        19:'train', 20:'tvmonitor'
    }

    image = cv2.imread(image_path)

    (h, w) = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        image, 0.007843, (300, 300), 127.5
    )

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):

        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:

            idx = int(detections[0, 0, i, 1])
            label = class_labels.get(idx, "Unknown")

            box = detections[0, 0, i, 3:7] * np.array(
                [w, h, w, h]
            )

            (startX, startY, endX, endY) = box.astype("int")

            cv2.rectangle(
                image,
                (startX, startY),
                (endX, endY),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                label,
                (startX, max(startY - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2
            )

    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Object Detection (MobileNet-SSD)")
    plt.axis('off')
    plt.show()


```

## Output
<img width="435" height="513" alt="image" src="https://github.com/user-attachments/assets/c21e313e-a75e-42de-a565-472f83ac6b0b" />

<img width="422" height="505" alt="image" src="https://github.com/user-attachments/assets/8ab62548-7f7e-4cd1-b104-47aa2b9e3834" />

<img width="391" height="512" alt="image" src="https://github.com/user-attachments/assets/fe8716eb-ba16-48ac-9de5-c4f96b70f4bb" />

<img width="375" height="505" alt="image" src="https://github.com/user-attachments/assets/f8b613fe-9a28-4fcc-91a8-b8aabe3cc2f8" />

## result
Thus, to write a Python program using OpenCV to perform image manipulations for the given objectives is executed sucessfully.




