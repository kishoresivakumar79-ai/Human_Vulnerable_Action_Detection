import cv2
import os

def extract_frames(video_path, output_dir, frame_rate=1.0):
    """
    Extract frames from a video file at a specified frame rate (frames per second).
    
    Args:
        video_path (str): Path to input video file.
        output_dir (str): Directory where frames will be saved.
        frame_rate (float): Number of frames to extract per second of video.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' does not exist.")
        return False
        
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'.")
        return False
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        print("Error: Video FPS is 0. Cannot extract frames.")
        cap.release()
        return False
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    print(f"Opened video: {video_path}")
    print(f"FPS: {fps:.2f}, Total frames: {total_frames}, Duration: {duration:.2f}s")
    
    # Calculate interval (in terms of frames) between extractions
    # e.g., if FPS is 30, and we want 1 frame per second, interval is 30.
    frame_interval = max(1, int(fps / frame_rate))
    
    count = 0
    extracted_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if count % frame_interval == 0:
            frame_name = f"frame_{extracted_count:05d}.jpg"
            dest_path = os.path.join(output_dir, frame_name)
            cv2.imwrite(dest_path, frame)
            extracted_count += 1
            
        count += 1
        
    cap.release()
    print(f"Frame extraction complete. Extracted {extracted_count} frames to '{output_dir}'.")
    return True

if __name__ == "__main__":
    # Test script if executed directly
    import sys
    if len(sys.argv) > 2:
        extract_frames(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python frame_extractor.py <video_path> <output_dir>")
