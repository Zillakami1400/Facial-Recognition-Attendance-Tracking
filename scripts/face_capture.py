import cv2
import os
import argparse
import face_recognition


def initialize_camera(source):
    """
    Initialize webcam or IP camera.
    source: 0 for webcam or IP camera URL
    """
    

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to access camera source: {source}")
    return cap


def capture_faces(person_name, camera_source, output_dir, num_images=20):
    person_dir = os.path.join(output_dir, person_name)
    os.makedirs(person_dir, exist_ok=True)

    cap = initialize_camera(camera_source)
    print(f"[INFO] Capturing {num_images} face images for '{person_name}'")

    captured = 0

    while captured < num_images:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)

        for (top, right, bottom, left) in face_locations:
            face_crop = frame[top:bottom, left:right]

            if face_crop.size == 0:
                continue

            image_path = os.path.join(
                person_dir, f"{person_name}_{captured + 1}.jpg"
            )
            cv2.imwrite(image_path, face_crop)
            captured += 1

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{captured}/{num_images}",
                (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            print(f"[INFO] Saved: {image_path}")

            if captured >= num_images:
                break

        cv2.imshow("Face Capture", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Face capture completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture face images for dataset")
    parser.add_argument("--name", required=True, help="Person name / label")
    parser.add_argument(
        "--camera",
        default="0",
        help="Camera source: 0 for webcam or IP camera URL",
    )
    parser.add_argument(
        "--output",
        default="data/known_faces",
        help="Directory to store captured faces",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=20,
        help="Number of face images to capture",
    )

    args = parser.parse_args()

    camera_source = 0 if args.camera == "0" else args.camera

    capture_faces(
        person_name=args.name,
        camera_source=camera_source,
        output_dir=args.output,
        num_images=args.num_images,
    )
