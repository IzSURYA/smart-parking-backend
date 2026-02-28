from flask import Flask, jsonify
import cv2
from ultralytics import YOLO

app = Flask(__name__)

model = YOLO("yolov8n.pt")

parking_slots = [
    (50, 200, 200, 350),
    (250, 200, 400, 350),
    (450, 200, 600, 350)
]

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    if boxAArea + boxBArea - interArea == 0:
        return 0

    return interArea / (boxAArea + boxBArea - interArea)


@app.route("/api/slots")
def get_slots():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return jsonify({"error": "Camera not working"})

    results = model(frame)
    detected_cars = []

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if cls == 2 and conf > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detected_cars.append((x1, y1, x2, y2))

    slot_status = []

    for slot in parking_slots:
        occupied = False
        for car in detected_cars:
            if calculate_iou(slot, car) > 0.2:
                occupied = True
                break
        slot_status.append("Occupied" if occupied else "Free")

    return jsonify({
        "total": len(slot_status),
        "occupied": slot_status.count("Occupied"),
        "free": slot_status.count("Free"),
        "slots": slot_status
    })


if __name__ == "__main__":
    app.run(debug=True)
