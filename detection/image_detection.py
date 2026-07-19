import os
import sys
import cv2

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.action_classifier import HumanActionDetector
from config import DETECTED_IMAGES_DIR, BEST_MODEL_PATH
from utils.logger import setup_logger

logger = setup_logger("image_detection")


def process_single_image(image_path, output_path=None,
                         model_path=BEST_MODEL_PATH,
                         backbone="mobilenet_v3_small"):
    """
    Run action classification on a single image file.
    Uses predict_image() which always runs inference (no frame-skip logic).
    Returns (output_path, label, confidence, probabilities).
    """
    if not os.path.exists(image_path):
        logger.error(f"Input image path '{image_path}' does not exist.")
        return None, None, 0.0, {}

    logger.info(f"Processing image: {image_path}")

    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        logger.error(f"cv2.imread could not read '{image_path}'.")
        return None, None, 0.0, {}

    # Run classifier
    detector = HumanActionDetector(model_path=model_path, backbone=backbone)
    annotated_frame, label, confidence, probs = detector.predict_image(frame)

    # Save annotated image
    if output_path is None:
        os.makedirs(DETECTED_IMAGES_DIR, exist_ok=True)
        filename = os.path.basename(image_path)
        output_path = os.path.join(DETECTED_IMAGES_DIR, f"detected_{filename}")

    cv2.imwrite(output_path, annotated_frame)
    logger.info(f"Saved annotated image to {output_path}")

    if label:
        logger.info(f"  Detected action: '{label}' ({confidence*100:.2f}%)")
    else:
        logger.warning("No action could be classified.")

    return output_path, label, confidence, probs


if __name__ == "__main__":
    if len(sys.argv) > 1:
        out, lbl, conf, _ = process_single_image(sys.argv[1])
        if lbl:
            print(f"Action: {lbl.upper()} | Confidence: {conf*100:.1f}%")
            print(f"Saved to: {out}")
    else:
        print("Usage: python image_detection.py <image_path>")
