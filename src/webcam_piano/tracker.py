"""Finds hands in camera images with MediaPipe."""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from webcam_piano.hands import drop_duplicates

POINTS_PER_HAND = 21
FINGERTIPS = (4, 8, 12, 16, 20)  # thumb to little finger
INDEX_FINGERTIP = 8
CONNECTIONS = tuple((c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS)


class HandTracker:
    """Use as a context manager."""

    def __init__(self, model: bytes, device: str = "cpu", max_hands: int = 2):
        self.device = device
        delegates = mp.tasks.BaseOptions.Delegate
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=model,
                delegate=delegates.GPU if device == "gpu" else delegates.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info) -> None:
        self._landmarker.close()

    def find_hands(self, image: np.ndarray, time: float) -> list[np.ndarray]:
        """Return one array per hand, holding the x and y of its 21 points in pixels."""
        # MediaPipe refuses a timestamp that is not later than the previous one.
        self._last_ms = max(int(time * 1000), self._last_ms + 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._last_ms
        )
        height, width = image.shape[:2]
        hands = [
            np.array([(point.x * width, point.y * height) for point in hand])
            for hand in result.hand_landmarks
        ]
        return drop_duplicates(hands)
