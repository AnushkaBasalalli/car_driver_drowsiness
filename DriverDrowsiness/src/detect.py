import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import tensorflow as tf

from src.utils import (
    AlarmPlayer,
    DrowsyEventLogger,
    preprocess_eye_image,
)


@dataclass
class DetectorConfig:
    model_path: str = "models/eye_state_cnn.keras"
    alarm_sound_path: str = "assets/alarm.wav"
    close_duration_threshold: float = 2.0
    ear_threshold: float = 0.21
    eye_open_prob_threshold: float = 0.5
    camera_index: int = 0


class DrowsinessDetector:
    def __init__(self, config: DetectorConfig):
        self.config = config
        self.model = self._load_model(config.model_path)
        self.alarm = AlarmPlayer(config.alarm_sound_path)
        self.logger = DrowsyEventLogger("logs/drowsy_events.csv")
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        self.closed_start_time = None
        self.no_eye_start_time = None

    @staticmethod
    def _load_model(model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at: {model_path}")
        return tf.keras.models.load_model(model_path)

    @staticmethod
    def _bbox_ear_like_ratio(eye_bbox):
        """Approximate EAR-like score from eye bounding box (height/width)."""
        _, _, w, h = eye_bbox
        if w <= 0:
            return 0.0
        return float(h) / float(w)

    def _predict_eye_open_prob(self, eye_roi):
        processed = preprocess_eye_image(eye_roi, image_size=(24, 24))
        prediction = self.model.predict(processed, verbose=0)[0][0]
        return float(prediction)

    def run(self):
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam.")

        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            status_text = "No Face"
            status_color = (0, 255, 255)
            avg_ear = 0.0
            left_prob = 0.0
            right_prob = 0.0

            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 0), 2)

                face_gray = gray[y : y + h, x : x + w]
                face_color = frame[y : y + h, x : x + w]
                eyes = self.eye_cascade.detectMultiScale(
                    face_gray, scaleFactor=1.1, minNeighbors=8, minSize=(20, 20)
                )
                eyes_sorted = sorted(eyes, key=lambda e: e[1])[:2]

                eye_probs = []
                ear_like_values = []

                for (ex, ey, ew, eh) in eyes_sorted:
                    cv2.rectangle(face_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 1)
                    eye_roi = face_color[ey : ey + eh, ex : ex + ew]
                    if eye_roi.size == 0:
                        continue
                    eye_probs.append(self._predict_eye_open_prob(eye_roi))
                    ear_like_values.append(self._bbox_ear_like_ratio((ex, ey, ew, eh)))

                if eye_probs:
                    self.no_eye_start_time = None
                    left_prob = float(eye_probs[0])
                    right_prob = float(eye_probs[1]) if len(eye_probs) > 1 else left_prob
                    avg_ear = float(np.mean(ear_like_values)) if ear_like_values else 0.0

                    ear_ratio_threshold = max(0.12, self.config.ear_threshold * 0.7)
                    # More conservative logic to catch closed eyes:
                    # if either signal strongly indicates closed, treat as closed.
                    avg_open_prob = (left_prob + right_prob) / 2.0
                    eyes_closed_by_cnn = avg_open_prob < self.config.eye_open_prob_threshold
                    eyes_closed_by_ear = avg_ear < ear_ratio_threshold
                    eyes_open = not (eyes_closed_by_cnn or eyes_closed_by_ear)
                else:
                    # Eye Haar detector often misses fully closed eyes.
                    # If face is visible but no eyes are detected for a short time,
                    # treat it as likely eye closure.
                    if self.no_eye_start_time is None:
                        self.no_eye_start_time = time.time()
                    no_eye_duration = time.time() - self.no_eye_start_time
                    eyes_open = no_eye_duration < 0.6

                if eyes_open:
                    self.closed_start_time = None
                    status_text = "Awake"
                    status_color = (0, 255, 0)
                    self.alarm.stop()
                else:
                    if self.closed_start_time is None:
                        self.closed_start_time = time.time()
                    closed_time = time.time() - self.closed_start_time

                    if closed_time >= self.config.close_duration_threshold:
                        status_text = "Drowsy"
                        status_color = (0, 0, 255)
                        self.alarm.play()
                        self.logger.log(avg_ear, left_prob, right_prob, status_text)
                    else:
                        status_text = "Eyes Closing"
                        status_color = (0, 165, 255)

            current_time = time.time()
            fps = 1.0 / max(current_time - prev_time, 1e-6)
            prev_time = current_time

            cv2.putText(
                frame,
                f"Status: {status_text}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                status_color,
                2,
            )
            cv2.putText(
                frame,
                f"EAR: {avg_ear:.3f}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"L-OpenProb: {left_prob:.2f}  R-OpenProb: {right_prob:.2f}",
                (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            cv2.imshow("Driver Drowsiness Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

        self.alarm.stop()
        cap.release()
        cv2.destroyAllWindows()


def run_detection(
    model_path: str = "models/eye_state_cnn.keras",
    alarm_sound_path: str = "assets/alarm.wav",
    close_duration_threshold: float = 2.0,
    ear_threshold: float = 0.21,
    eye_open_prob_threshold: float = 0.5,
    camera_index: int = 0,
):
    config = DetectorConfig(
        model_path=model_path,
        alarm_sound_path=alarm_sound_path,
        close_duration_threshold=close_duration_threshold,
        ear_threshold=ear_threshold,
        eye_open_prob_threshold=eye_open_prob_threshold,
        camera_index=camera_index,
    )
    detector = DrowsinessDetector(config)
    detector.run()
