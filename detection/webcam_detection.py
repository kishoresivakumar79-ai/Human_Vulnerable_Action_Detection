import os
import sys
import cv2
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.action_classifier import HumanActionDetector
from config import BEST_MODEL_PATH
from utils.logger import setup_logger

logger = setup_logger("webcam_detection")

def start_webcam_detection(
    model_path=BEST_MODEL_PATH,
    backbone="mobilenet_v3_small",
    camera_index=0,
    history_len=15,
    conf_threshold=0.35,
    infer_every=3
):
    """
    Launch a real-time webcam action detection window.

    Controls:
      q / ESC  — quit
      +        — increase inference frequency (more accurate, slower)
      -        — decrease inference frequency (faster display)
      r        — reset prediction history
    """
    logger.info("Initialising webcam detection...")

    detector = HumanActionDetector(
        model_path=model_path,
        backbone=backbone,
        history_len=history_len,
        conf_threshold=conf_threshold,
        infer_every=infer_every
    )

    # Try to open camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        # Try DirectShow backend on Windows as fallback
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        logger.error("Could not open webcam. Check camera connection.")
        print("\n[ERROR] Camera could not be opened. Verify your webcam is connected and not in use by another app.")
        return False

    # Set a reasonable resolution to avoid excessive processing time
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info(f"Camera opened: {actual_w}x{actual_h}")

    print("\n" + "="*62)
    print("  HUMAN VULNERABLE ACTION DETECTION — WEBCAM LIVE")
    print("-"*62)
    print("  Keys:  Q / ESC  = Quit")
    print("         +        = Infer more often (accurate, slower)")
    print("         -        = Infer less often (faster display)")
    print("         R        = Reset prediction history")
    print("="*62 + "\n")

    window_name = "Human Vulnerable Action Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 900, 560)

    # FPS tracking
    fps_buffer   = []
    prev_time    = time.time()
    frame_count  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to read frame — retrying...")
            cv2.waitKey(100)
            continue

        # Mirror the frame (more natural selfie-cam view)
        frame = cv2.flip(frame, 1)

        # Run detection + overlay
        annotated, _ = detector.detect_and_classify(frame)

        # Calculate display FPS
        now = time.time()
        fps_buffer.append(1.0 / max(now - prev_time, 1e-6))
        prev_time = now
        if len(fps_buffer) > 20:
            fps_buffer.pop(0)
        display_fps = sum(fps_buffer) / len(fps_buffer)

        # Draw FPS counter (top-left, below the banner)
        cv2.putText(annotated, f"FPS: {display_fps:.1f}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (80, 220, 80), 2, cv2.LINE_AA)

        # Draw infer-every info
        cv2.putText(annotated,
                    f"Infer every {detector.infer_every}f  |  History {detector.history_len}f",
                    (10, 115), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (130, 130, 130), 1, cv2.LINE_AA)

        cv2.imshow(window_name, annotated)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):            # q or ESC
            logger.info("Quit command received.")
            break
        elif key == ord('+') or key == ord('='):        # + key
            detector.infer_every = max(1, detector.infer_every - 1)
            logger.info(f"infer_every -> {detector.infer_every}")
        elif key == ord('-') or key == ord('_'):        # - key
            detector.infer_every = min(15, detector.infer_every + 1)
            logger.info(f"infer_every -> {detector.infer_every}")
        elif key in (ord('r'), ord('R')):               # r key
            detector.label_history.clear()
            detector._last_label = None
            detector._last_probs = {}
            logger.info("Prediction history reset.")

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    logger.info(f"Webcam session ended after {frame_count} frames.")
    return True


if __name__ == "__main__":
    start_webcam_detection()
