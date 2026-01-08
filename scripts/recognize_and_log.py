import cv2
import pickle
import face_recognition
import numpy as np
import os
from datetime import datetime
import argparse


ENCODINGS_PATH = "data/face_encodings.pkl"
ATTENDANCE_FILE = "data/attendance/attendance.csv"
RECOGNITION_THRESHOLD = 0.5


def load_encodings():
    if not os.path.exists(ENCODINGS_PATH):
        raise FileNotFoundError(
            "Face encodings not found. Run encode_faces.py first."
        )

    with open(ENCODINGS_PATH, "rb") as f:
        data = pickle.load(f)

    return data["encodings"], data["names"]


def initialize_camera(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to access camera source: {source}")
    return cap


def mark_attendance(name):
    os.makedirs(os.path.dirname(ATTENDANCE_FILE), exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ATTENDANCE_FILE, "a") as f:
        f.write(f"{name},{timestamp}\n")

    print(f"[INFO] Attendance marked for {name} at {timestamp}")


def recognize_and_log(camera_source):
    known_encodings, known_names = load_encodings()
    cap = initialize_camera(camera_source)

    marked_names = set()

    print("[INFO] Starting live attendance system...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(
            rgb_frame, face_locations
        )

        for (top, right, bottom, left), face_encoding in zip(
            face_locations, face_encodings
        ):
            distances = face_recognition.face_distance(
                known_encodings, face_encoding
            )

            best_match_index = np.argmin(distances)
            name = "Unknown"

            if distances[best_match_index] < RECOGNITION_THRESHOLD:
                name = known_names[best_match_index]

                if name not in marked_names:
                    mark_attendance(name)
                    marked_names.add(name)

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(
                frame,
                name,
                (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        cv2.imshow("Face Recognition Attendance", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Attendance session ended.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-time face recognition attendance system"
    )
    parser.add_argument(
        "--camera",
        default="0",
        help="Camera source: 0 for webcam or IP camera URL",
    )

    args = parser.parse_args()
    camera_source = 0 if args.camera == "0" else args.camera

    recognize_and_log(camera_source)
