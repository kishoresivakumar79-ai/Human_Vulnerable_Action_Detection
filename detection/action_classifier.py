import os
import sys
import cv2
import torch
import numpy as np
from collections import deque, Counter

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.predict import ActionPredictor
from utils.logger import setup_logger

logger = setup_logger("action_classifier")

# Action-to-colour mapping for vivid, distinctive UI colours
ACTION_COLORS = {
    "drinking":    (0,   200, 255),   # Amber
    "eating":      (0,   255, 128),   # Green
    "fighting":    (0,   0,   255),   # Red
    "running":     (255, 128, 0  ),   # Blue-Orange
    "sitting":     (255, 200, 0  ),   # Cyan-Yellow
    "sleeping":    (180, 0,   180),   # Purple
    "texting":     (0,   255, 255),   # Yellow
    "using_laptop":(255, 0,   200),   # Magenta
}

def get_action_color(label):
    return ACTION_COLORS.get(label, (0, 200, 255))

def draw_modern_overlay(frame, label, confidence, probabilities, history_label):
    """
    Draw a premium HUD overlay:
      - Top banner with predicted class & confidence
      - Side panel with live probability bars for all 8 classes
      - Smoothed prediction indicator
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    color = get_action_color(label)

    # ---- Top banner ----
    banner_h = 64
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 30), -1)

    label_text = f"  ACTION: {label.upper().replace('_', ' ')}"
    conf_text  = f"CONF: {confidence*100:.1f}%"

    cv2.putText(overlay, label_text, (10, 44),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA)
    cv2.putText(overlay, conf_text, (w - 220, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (200, 200, 200), 1, cv2.LINE_AA)

    # Coloured confidence bar across top
    bar_width = int(w * confidence)
    cv2.rectangle(overlay, (0, banner_h - 5), (bar_width, banner_h), color, -1)

    # ---- Side probability panel ----
    panel_w = 220
    panel_x = w - panel_w - 8
    panel_y = banner_h + 8
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)

    cv2.rectangle(overlay, (panel_x - 6, panel_y - 6),
                  (w - 4, panel_y + len(sorted_probs) * 30 + 8), (18, 18, 28), -1)

    for i, (cls, prob) in enumerate(sorted_probs):
        y = panel_y + i * 30
        bar_len = int((panel_w - 80) * prob)
        c = get_action_color(cls)

        # Background bar
        cv2.rectangle(overlay, (panel_x, y + 6), (panel_x + panel_w - 80, y + 22),
                      (45, 45, 55), -1)
        # Filled bar
        if bar_len > 0:
            cv2.rectangle(overlay, (panel_x, y + 6), (panel_x + bar_len, y + 22), c, -1)

        # Class label
        short = cls[:10].upper()
        cv2.putText(overlay, short, (panel_x - 2, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA)
        # Percentage
        cv2.putText(overlay, f"{prob*100:.0f}%",
                    (panel_x + panel_w - 76, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA)

    # ---- Smoothed history label (bottom strip) ----
    if history_label:
        cv2.rectangle(overlay, (0, h - 38), (w, h), (20, 20, 30), -1)
        cv2.putText(overlay, f"  SMOOTHED: {history_label.upper().replace('_', ' ')}",
                    (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 230, 255), 2, cv2.LINE_AA)

    # Blend overlay with original frame
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    return frame


class HumanActionDetector:
    def __init__(self, model_path=None, backbone="mobilenet_v3_small",
                 history_len=15, conf_threshold=0.35, infer_every=3):
        """
        Webcam-optimised action detector with temporal smoothing.

        Args:
            history_len:    Number of recent frames to vote over for stable predictions.
            conf_threshold: Minimum confidence required to display a classification.
            infer_every:    Run model inference only every N frames (speeds up display FPS).
        """
        from config import BEST_MODEL_PATH
        path = model_path or BEST_MODEL_PATH

        self.predictor     = ActionPredictor(model_path=path, backbone=backbone)
        self.history_len   = history_len
        self.conf_threshold = conf_threshold
        self.infer_every   = infer_every

        # Circular buffer of recent predictions
        self.label_history = deque(maxlen=history_len)
        # Cached last inference result (reused between infer frames)
        self._last_label  = None
        # Start at -1 so the very first detect_and_classify call always runs inference
        # (after += 1 it becomes 0; 0 % infer_every == 0 is always True)
        self._last_conf   = 0.0
        self._last_probs  = {}
        self._frame_count = -1

        logger.info(f"HumanActionDetector ready | history={history_len} | "
                    f"conf_threshold={conf_threshold} | infer_every={infer_every}")

    def predict_image(self, frame):
        """
        Direct single-image classification — always runs inference, ignores
        frame-skip and history smoothing. For use in Streamlit / image_detection.

        Returns:
            annotated_frame (np.ndarray): Frame with HUD overlay.
            label (str): Predicted class name.
            confidence (float): Top class probability.
            probabilities (dict): All class probabilities.
        """
        annotated = frame.copy()
        h, w = frame.shape[:2]

        label, confidence, probs = self.predictor.predict_numpy_array(frame)

        if label:
            draw_modern_overlay(annotated, label, confidence, probs, label)
        else:
            cv2.putText(annotated, "Could not classify image",
                        (10, 40), cv2.FONT_HERSHEY_DUPLEX,
                        1.0, (80, 80, 220), 2, cv2.LINE_AA)

        return annotated, label, confidence, probs

    def _smoothed_label(self):
        """Return the majority-vote label from the recent history buffer."""
        if not self.label_history:
            return None
        counter = Counter(self.label_history)
        return counter.most_common(1)[0][0]

    def detect_and_classify(self, frame):
        """
        Classify a webcam frame and return the annotated frame + detection info.
        Inference runs every `infer_every` frames; display updates every frame.
        """
        self._frame_count += 1
        annotated = frame.copy()
        h, w = frame.shape[:2]

        # Run inference on selected frames
        if self._frame_count % self.infer_every == 0:
            label, conf, probs = self.predictor.predict_numpy_array(frame)
            if label and conf >= self.conf_threshold:
                self._last_label = label
                self._last_conf  = conf
                self._last_probs = probs
                self.label_history.append(label)

        # If we have a cached prediction, render the overlay
        if self._last_label and self._last_probs:
            smoothed = self._smoothed_label()
            draw_modern_overlay(annotated, self._last_label, self._last_conf,
                                self._last_probs, smoothed)

            detections = [{
                "bbox":        (0, 0, w, h),
                "label":       self._last_label,
                "confidence":  self._last_conf,
                "probabilities": self._last_probs,
                "smoothed":    smoothed,
                "is_fallback": True
            }]
        else:
            # Draw a "waiting" banner when confidence is too low
            cv2.rectangle(annotated, (0, 0), (w, 55), (20, 20, 30), -1)
            cv2.putText(annotated, "  Detecting action...",
                        (10, 38), cv2.FONT_HERSHEY_DUPLEX,
                        1.0, (150, 150, 150), 1, cv2.LINE_AA)
            detections = []

        return annotated, detections
