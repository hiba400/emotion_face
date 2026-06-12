# -*- coding: utf-8 -*-
"""
Face Emotion Detector
=====================
Detects faces and emotions in real-time (webcam) or from images.

Emotions: happy, sad, angry, fear, disgust, surprise, neutral

Requirements:
    pip install deepface opencv-python tf-keras

Usage:
    python emotion_detector.py                   # Webcam (live)
    python emotion_detector.py --image photo.jpg # Static image
"""

import cv2
import argparse
import sys

# Emotion -> BGR color mapping for OpenCV
EMOTION_COLORS = {
    "happy":    (0, 255, 128),
    "sad":      (255, 80,  80),
    "angry":    (0,   0, 255),
    "fear":     (128, 0, 255),
    "disgust":  (0, 165, 255),
    "surprise": (0, 255, 255),
    "neutral":  (200, 200, 200),
}


def load_deepface():
    try:
        from deepface import DeepFace
        return DeepFace
    except ImportError:
        print("\n[ERROR] DeepFace not installed.")
        print("Run:  pip install deepface opencv-python tf-keras\n")
        sys.exit(1)


def draw_results(frame, face_data):
    for face in face_data:
        region = face.get("region", {})
        x = region.get("x", 0)
        y = region.get("y", 0)
        w = region.get("w", 0)
        h = region.get("h", 0)

        emotions = face.get("emotion", {})
        dominant = face.get("dominant_emotion", "neutral").lower()
        color    = EMOTION_COLORS.get(dominant, (255, 255, 255))

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Label above box
        label = "{} {:.1f}%".format(dominant.upper(), emotions.get(dominant, 0))
        cv2.rectangle(frame, (x, y - 28), (x + w, y), color, -1)
        cv2.putText(frame, label, (x + 4, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

        # Score bars for top-4 emotions
        sorted_emo = sorted(emotions.items(), key=lambda e: e[1], reverse=True)[:4]
        bar_x = x + w + 8
        bar_max_w = 110

        for i, (emo, score) in enumerate(sorted_emo):
            ey      = y + i * 22
            bar_w   = int(score / 100 * bar_max_w)
            b_color = EMOTION_COLORS.get(emo, (200, 200, 200))
            cv2.rectangle(frame, (bar_x, ey), (bar_x + bar_w, ey + 14), b_color, -1)
            cv2.putText(frame,
                        "{} {:.0f}%".format(emo[:3], score),
                        (bar_x + bar_max_w + 4, ey + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)
    return frame


def run_webcam(DeepFace):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)

    print("[INFO] Webcam started. Press Q to quit.")
    frame_counter = 0
    last_faces    = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame_counter += 1
        if frame_counter % 2 == 0:
            try:
                results    = DeepFace.analyze(
                    frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True,
                )
                last_faces = results if isinstance(results, list) else [results]
            except Exception:
                last_faces = []

        frame = draw_results(frame, last_faces)
        cv2.putText(frame, "Emotion Detector  |  Q = quit",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        cv2.imshow("Face Emotion Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


def run_image(DeepFace, image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print("[ERROR] Cannot read image: {}".format(image_path))
        sys.exit(1)

    print("[INFO] Analysing {} ...".format(image_path))
    try:
        results = DeepFace.analyze(
            frame,
            actions=["emotion"],
            enforce_detection=True,
            silent=True,
        )
        faces = results if isinstance(results, list) else [results]
    except Exception as e:
        print("[WARN] No face detected or error: {}".format(e))
        faces = []

    for i, face in enumerate(faces):
        dominant = face.get("dominant_emotion", "?")
        scores   = face.get("emotion", {})
        print("\nFace #{}  ->  {}".format(i + 1, dominant.upper()))
        for emo, score in sorted(scores.items(), key=lambda e: e[1], reverse=True):
            bar = "#" * int(score / 5)
            print("  {:<10} {:5.1f}%  {}".format(emo, score, bar))

    frame = draw_results(frame, faces)

    h, w = frame.shape[:2]
    if max(h, w) > 900:
        scale = 900 / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    cv2.imshow("Emotion Detection Result  |  press any key to close", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Face emotion detector")
    parser.add_argument("--mode",  choices=["webcam", "image"], default="webcam")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to image file")
    args = parser.parse_args()

    if args.mode == "image" or args.image:
        if not args.image:
            parser.error("--image PATH is required for image mode.")
        DeepFace = load_deepface()
        run_image(DeepFace, args.image)
    else:
        DeepFace = load_deepface()
        run_webcam(DeepFace)
        


if __name__ == "__main__":
    main()