import os
import sys
import cv2
import time

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.action_classifier import HumanActionDetector
from config import DETECTED_VIDEOS_DIR, BEST_MODEL_PATH
from utils.logger import setup_logger

logger = setup_logger("video_detection")

def process_video_file(video_path, output_path=None, model_path=BEST_MODEL_PATH, backbone="mobilenet_v3_small", progress_callback=None):
    """
    Run human detection and action classification on a video file.
    """
    if not os.path.exists(video_path):
        logger.error(f"Input video path '{video_path}' does not exist.")
        return None
        
    logger.info(f"Processing video: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video file '{video_path}'.")
        return None
        
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    logger.info(f"Video Properties: Resolution: {width}x{height}, FPS: {fps:.2f}, Total Frames: {total_frames}")
    
    # Setup output path
    if output_path is None:
        os.makedirs(DETECTED_VIDEOS_DIR, exist_ok=True)
        filename = os.path.basename(video_path)
        output_path = os.path.join(DETECTED_VIDEOS_DIR, f"detected_{filename}")
        
    # Setup video writer
    # Use MP4V codec which is highly compatible with web browsers (Streamlit)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize action detector
    detector = HumanActionDetector(model_path=model_path, backbone=backbone)
    
    frame_count = 0
    start_time = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Process frame
        annotated_frame, detections = detector.detect_and_classify(frame)
        
        # Write frame
        out.write(annotated_frame)
        
        frame_count += 1
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed
            progress = (frame_count / total_frames) * 100
            logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames) | Speed: {current_fps:.1f} FPS")
            
            if progress_callback:
                progress_callback(frame_count, total_frames)
                
    cap.release()
    out.release()
    
    duration = time.time() - start_time
    logger.info(f"Video processing finished in {duration:.1f}s. Saved to {output_path}")
    return output_path

if __name__ == "__main__":
    if len(sys.argv) > 1:
        process_video_file(sys.argv[1])
    else:
        logger.info("Usage: python video_detection.py <video_path>")
