import cv2
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


model = YOLO("yolo26n.pt")


tracker = DeepSort(max_age=30)

cap = cv2.VideoCapture(0)

prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    detections = []

    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            confidence = float(box.conf[0])

            class_id = int(box.cls[0])

            if confidence > 0.4:

                detections.append(
                    (
                        [x1, y1, x2 - x1, y2 - y1],
                        confidence,
                        class_id
                    )
                )

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:

        if not track.is_confirmed():
            continue

        l, t, r, b = track.to_ltrb()

        track_id = track.track_id
        class_id = track.get_det_class()

        label = model.names[class_id]

        cv2.rectangle(
            frame,
            (int(l), int(t)),
            (int(r), int(b)),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{label} ID:{track_id}",
            (int(l), int(t) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow("YOLO26 + Deep SORT", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()