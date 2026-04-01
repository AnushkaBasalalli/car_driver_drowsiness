import csv
import os
import time
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


LEFT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]


def euclidean_distance(point_a: Sequence[float], point_b: Sequence[float]) -> float:
    """Return Euclidean distance between two 2D points."""
    return float(np.linalg.norm(np.array(point_a) - np.array(point_b)))


def calculate_ear(eye_points: List[Tuple[float, float]]) -> float:
    """
    Calculate Eye Aspect Ratio (EAR) from 6 eye landmarks.
    Expected order: [p1, p2, p3, p4, p5, p6]
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    if len(eye_points) != 6:
        return 0.0

    p1, p2, p3, p4, p5, p6 = eye_points
    vertical_1 = euclidean_distance(p2, p6)
    vertical_2 = euclidean_distance(p3, p5)
    horizontal = euclidean_distance(p1, p4)

    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return float(ear)


def landmarks_to_pixel_coords(
    landmarks, image_width: int, image_height: int, indices: List[int]
) -> List[Tuple[int, int]]:
    """Convert selected Mediapipe landmarks into image pixel coordinates."""
    coords = []
    for idx in indices:
        x = int(landmarks[idx].x * image_width)
        y = int(landmarks[idx].y * image_height)
        coords.append((x, y))
    return coords


def extract_eye_roi(
    frame: np.ndarray,
    eye_points: List[Tuple[int, int]],
    padding: int = 5,
) -> Optional[np.ndarray]:
    """Extract eye crop from frame using eye landmark polygon bounds."""
    if not eye_points:
        return None

    xs = [p[0] for p in eye_points]
    ys = [p[1] for p in eye_points]
    x_min = max(min(xs) - padding, 0)
    x_max = min(max(xs) + padding, frame.shape[1] - 1)
    y_min = max(min(ys) - padding, 0)
    y_max = min(max(ys) + padding, frame.shape[0] - 1)

    if x_max <= x_min or y_max <= y_min:
        return None

    return frame[y_min:y_max, x_min:x_max]


def preprocess_eye_image(eye_roi: np.ndarray, image_size: Tuple[int, int] = (24, 24)) -> np.ndarray:
    """Resize, grayscale and normalize eye image for CNN input."""
    gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, image_size)
    normalized = resized.astype("float32") / 255.0
    normalized = np.expand_dims(normalized, axis=-1)  # H, W, C
    normalized = np.expand_dims(normalized, axis=0)   # Batch
    return normalized


class AlarmPlayer:
    """Simple alarm helper that uses pygame mixer for audio playback."""

    def __init__(self, alarm_path: str):
        self.alarm_path = alarm_path
        self._initialized = False
        self._audio_ready = False
        self._fallback_beeping = False

    def _lazy_init(self) -> None:
        if self._initialized:
            return

        self._initialized = True
        if not os.path.exists(self.alarm_path):
            return

        try:
            import pygame

            pygame.mixer.init()
            pygame.mixer.music.load(self.alarm_path)
            self._audio_ready = True
        except Exception:
            self._audio_ready = False

    def play(self) -> None:
        self._lazy_init()
        if self._audio_ready:
            import pygame

            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(-1)
            return

        # Fallback: simple Windows beep loop using winsound (non-blocking style)
        # We trigger a single short beep here; repeating is handled by being
        # called every frame while drowsy.
        try:
            import winsound

            # frequency, duration(ms)
            winsound.Beep(2000, 200)
        except Exception:
            # If winsound is not available (non-Windows), silently ignore.
            pass

    def stop(self) -> None:
        if not self._audio_ready:
            return

        import pygame

        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()


class DrowsyEventLogger:
    """CSV logger for drowsiness events."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._ensure_header()
        self._last_log_time = 0.0
        self.cooldown_seconds = 3.0

    def _ensure_header(self) -> None:
        if os.path.exists(self.log_path):
            return
        with open(self.log_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["timestamp", "ear", "left_eye_open_prob", "right_eye_open_prob", "status"])

    def log(self, ear: float, left_prob: float, right_prob: float, status: str) -> None:
        now = time.time()
        if now - self._last_log_time < self.cooldown_seconds:
            return
        self._last_log_time = now

        with open(self.log_path, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    round(ear, 4),
                    round(left_prob, 4),
                    round(right_prob, 4),
                    status,
                ]
            )
