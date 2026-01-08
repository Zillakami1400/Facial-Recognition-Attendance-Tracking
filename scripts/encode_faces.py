import os
import cv2
import pickle
import face_recognition


KNOWN_FACES_DIR = "data/known_faces"
ENCODINGS_PATH = "data/face_encodings.pkl"


def encode_known_faces():
    known_encodings = []
    known_names = []

    print("[INFO] Encoding known faces...")

    for person_name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, person_name)

        if not os.path.isdir(person_dir):
            continue

        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)

            image = cv2.imread(image_path)
            if image is None:
                continue

            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_image)
            face_encodings = face_recognition.face_encodings(
                rgb_image, face_locations
            )

            if len(face_encodings) == 0:
                print(f"[WARN] No face found in {image_path}")
                continue

            known_encodings.append(face_encodings[0])
            known_names.append(person_name)

    data = {
        "encodings": known_encodings,
        "names": known_names,
    }

    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(data, f)

    print(
        f"[INFO] Encoding complete. Total faces encoded: {len(known_encodings)}"
    )
    print(f"[INFO] Encodings saved to {ENCODINGS_PATH}")


if __name__ == "__main__":
    encode_known_faces()
