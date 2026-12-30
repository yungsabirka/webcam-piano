"""Estimates with a neural network how far away each part of a picture is."""

import cv2
import numpy as np
import onnxruntime as ort

HEIGHT = 280  # the network needs multiples of 14
MEAN, SPREAD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class DepthEstimator:
    def __init__(self, model: bytes, threads: int = 4):
        options = ort.SessionOptions()
        # Leave processor time for the hand tracking between two pictures.
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Return metres for a small version of the picture. The scale is only a rough guess."""
        width = max(round(image.shape[1] / image.shape[0] * HEIGHT / 14), 1) * 14
        small = cv2.resize(image, (width, HEIGHT), interpolation=cv2.INTER_AREA)
        colors = (small[:, :, ::-1] / 255 - MEAN) / SPREAD
        colors = colors.transpose(2, 0, 1)[None].astype(np.float32)
        return self._session.run(None, {"image": colors})[0].reshape(HEIGHT, width)
