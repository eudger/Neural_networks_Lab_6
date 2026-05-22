import cv2

model_file = "res10_300x300_ssd_iter_140000.caffemodel"
config_file = "deploy.prototxt.txt"

net = cv2.dnn.readNetFromCaffe(config_file, model_file)

img = cv2.imread("F1_drivers.png")
h, w = img.shape[:2]

blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), [104.0, 177.0, 123.0])

net.setInput(blob)
detections = net.forward()

for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]
    if confidence > 0.5:
        box = detections[0, 0, i, 3:7] * [w, h, w, h]
        (x1, y1, x2, y2) = box.astype("int")
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        label = f"DNN: {confidence:.2f}"
        cv2.putText(img, label, (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

cv2.imshow('OpenCV DNN', img)
cv2.waitKey()