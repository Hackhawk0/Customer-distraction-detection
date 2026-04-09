import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    person_detected = False
    phone_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label == "person":
                person_detected = True

            if label == "cell phone":
                phone_detected = True

    if not person_detected:
        status = "AWAY FROM COMPUTER"
        color = (0,0,255)

    elif phone_detected:
        status = "USING MOBILE"
        color = (0,0,255)

    else:
        status = "WORKING"
        color = (0,255,0)

    cv2.putText(frame,status,(30,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,color,3)

    cv2.imshow("Office Monitor",frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()