import cv2
from ultralytics import YOLO


def main():
    model = YOLO("runs/detect/runs_drowsiness/yolov8n_baseline_full/weights/best.pt")
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=0.35, device=0, verbose=False)
        annotated_frame = results[0].plot()
        cv2.imshow("Drowsiness Detection Baseline", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()