import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import time

# Add root folder to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import (
    RAW_DATA_DIR, SPLIT_DATA_DIR, BEST_MODEL_PATH, LAST_MODEL_PATH,
    REPORTS_DIR, load_class_labels, SPLIT_RATIOS
)
from preprocessing.dataset_split import split_dataset
from models.train_model import train_classifier
from detection.action_classifier import HumanActionDetector
from detection.image_detection import process_single_image
from detection.video_detection import process_video_file

# Page configuration
st.set_page_config(
    page_title="Human Action Detection Dashboard",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom CSS Styling
st.markdown("""
<style>
    /* Dark Slate / Teal accent design system */
    .reportview-container {
        background: #0e1117;
    }
    .main .block-container {
        padding-top: 2rem;
    }
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        color: #f0f2f6;
    }
    .stButton>button {
        background-color: #00a8cc;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #00d2fc;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 168, 204, 0.4);
    }
    .card {
        background-color: #1a1e27;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid #2d3139;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #00d2fc;
        margin-bottom: 0.2rem;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        border-radius: 9999px;
        background-color: #2d3748;
        color: #cbd5e0;
        margin-right: 0.5rem;
    }
    .badge-primary {
        background-color: rgba(0, 168, 204, 0.2);
        color: #00d2fc;
        border: 1px solid rgba(0, 168, 204, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Main Title Banner
st.markdown("""
<div style="background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); padding: 2rem; border-radius: 12px; margin-bottom: 2rem;">
    <h1 style="color: white; margin: 0; font-size: 2.5rem;">🚶 Human Vulnerable Action Detection</h1>
    <p style="color: #cbd5e0; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
        Real-time classification of vulnerable and normal actions: text, laptop, eating, sleeping, fighting, running, drinking, sitting.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/nolan/128/walking.png", width=80)
st.sidebar.markdown("### Navigation Control")
page = st.sidebar.radio("Go to:", ["Overview & Dataset", "Model Training", "Action Inference Hub", "Real-Time Webcam Launcher"])

# Fetch class list
classes = load_class_labels()

# Helper to render metrics in a card
def render_metric_card(label, value, description=""):
    st.markdown(f"""
    <div class="card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
        <small style="color: #718096;">{description}</small>
    </div>
    """, unsafe_allow_html=True)

# ----------------- PAGE 1: OVERVIEW & DATASET -----------------
if page == "Overview & Dataset":
    st.header("📊 Dataset Overview & Statistics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        raw_count = 0
        if os.path.exists(RAW_DATA_DIR):
            for r, d, f in os.walk(RAW_DATA_DIR):
                raw_count += len([file for file in f if file.lower().endswith(('.jpg', '.jpeg', '.png'))])
        render_metric_card("Raw Dataset Images", raw_count, f"Source: {RAW_DATA_DIR}")
        
    with col2:
        class_count = len(classes)
        render_metric_card("Identified Classes", class_count, f"Classes: {', '.join(classes)}")
        
    with col3:
        status_text = "Ready to train" if os.path.exists(SPLIT_DATA_DIR) and len(os.listdir(SPLIT_DATA_DIR)) > 0 else "Needs splitting"
        render_metric_card("Dataset Status", status_text, "Shuffled and split into train/val/test splits")
        
    # Dataset Splitting Section
    st.subheader("⚙️ Dataset Splitter")
    st.write("Rearrange raw files under `Dataset/` into clean `dataset/train/`, `dataset/validation/`, and `dataset/test/` folders.")
    
    col_split1, col_split2 = st.columns([1, 2])
    with col_split1:
        if st.button("🔄 Split Raw Dataset Now"):
            with st.spinner("Splitting and copying files..."):
                success = split_dataset()
                if success:
                    st.success("Dataset split completed successfully!")
                    st.rerun()
                else:
                    st.error("Error splitting dataset. Make sure folders exist in Dataset/")
                    
    with col_split2:
        st.info(f"Split proportions configured as: Train: {SPLIT_RATIOS['train']*100:.0f}%, Val: {SPLIT_RATIOS['val']*100:.0f}%, Test: {SPLIT_RATIOS['test']*100:.0f}%")
        
    # Class Distribution chart
    st.subheader("📈 Class Distribution")
    dist_data = []
    if os.path.exists(RAW_DATA_DIR):
        for c in classes:
            class_dir = os.path.join(RAW_DATA_DIR, c)
            if os.path.isdir(class_dir):
                count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                dist_data.append({"Class": c, "ImagesCount": count})
                
    if dist_data:
        df = pd.DataFrame(dist_data)
        st.bar_chart(df.set_index("Class"))
        
        # Show sample images
        st.subheader("🖼️ Class Preview Samples")
        selected_class = st.selectbox("Select a class to preview random samples:", classes)
        class_preview_dir = os.path.join(RAW_DATA_DIR, selected_class)
        if os.path.exists(class_preview_dir):
            images = [f for f in os.listdir(class_preview_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if images:
                sample_imgs = np.random.choice(images, min(4, len(images)), replace=False)
                cols_img = st.columns(len(sample_imgs))
                for idx, img_name in enumerate(sample_imgs):
                    with cols_img[idx]:
                        img_path = os.path.join(class_preview_dir, img_name)
                        st.image(img_path, caption=img_name, use_container_width=True)
            else:
                st.warning("No images found in this class folder.")

# ----------------- PAGE 2: MODEL TRAINING -----------------
elif page == "Model Training":
    st.header("🧠 Model Training Control Room")
    
    st.write("Configure model hyperparameters and train the action classifier model on the CPU/GPU.")
    
    col_t1, col_t2 = st.columns([1, 2])
    
    with col_t1:
        st.markdown('<div class="card"><h3>Hyperparameters</h3>', unsafe_allow_html=True)
        backbone_opt = st.selectbox("Backbone Architecture:", ["mobilenet_v3_small", "resnet18"])
        epochs_opt = st.slider("Epochs:", min_value=1, max_value=25, value=5)
        batch_opt = st.select_slider("Batch Size:", options=[8, 16, 32], value=16)
        lr_opt = st.selectbox("Learning Rate:", [1e-4, 5e-4, 1e-3, 5e-3], index=2)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Training triggers
        start_btn = st.button("🔥 Start Model Training")
        
    with col_t2:
        st.markdown('<div class="card"><h3>Live Training Monitor</h3>', unsafe_allow_html=True)
        
        status_placeholder = st.empty()
        progress_bar = st.progress(0)
        
        chart_placeholder = st.empty()
        
        if start_btn:
            status_placeholder.markdown("⏳ **Initializing Training...**")
            
            # Simple arrays to track progress
            train_losses = []
            train_accs = []
            val_losses = []
            val_accs = []
            
            # Progress callback to draw chart in real-time
            def ui_progress_callback(epoch, total_epochs, t_loss, t_acc, v_loss, v_acc):
                status_placeholder.markdown(
                    f"🏃 **Training Epoch {epoch}/{total_epochs}** | "
                    f"Train Loss: **{t_loss:.4f}** Acc: **{t_acc*100:.2f}%** | "
                    f"Val Loss: **{v_loss:.4f}** Acc: **{v_acc*100:.2f}%**"
                )
                progress_bar.progress(epoch / total_epochs)
                
                train_losses.append(t_loss)
                train_accs.append(t_acc)
                val_losses.append(v_loss)
                val_accs.append(v_acc)
                
                # Plot charts dynamically
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
                ax1.plot(train_losses, 'r-o', label="Train Loss")
                ax1.plot(val_losses, 'b-s', label="Val Loss")
                ax1.set_title("Loss Curve")
                ax1.grid(True)
                ax1.legend()
                
                ax2.plot(train_accs, 'r-o', label="Train Acc")
                ax2.plot(val_accs, 'b-s', label="Val Acc")
                ax2.set_title("Accuracy Curve")
                ax2.grid(True)
                ax2.legend()
                
                fig.tight_layout()
                chart_placeholder.pyplot(fig)
                plt.close(fig)
                
            success = train_classifier(
                backbone=backbone_opt,
                epochs=epochs_opt,
                lr=lr_opt,
                batch_size=batch_opt,
                progress_callback=ui_progress_callback
            )
            
            if success:
                st.success("🎉 Model training completed and weights saved successfully!")
            else:
                st.error("❌ Training failed. Please check log files or verify dataset split.")
        else:
            # If training has already been run and learning curves exist, show them
            curves_path = os.path.join(REPORTS_DIR, "learning_curves.png")
            if os.path.exists(curves_path):
                st.image(curves_path, caption="Previous Training History Curves", use_container_width=True)
            else:
                st.info("No training history chart found. Run training to generate curves.")
                
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Validation evaluations metrics
    st.subheader("📈 Model Evaluation Results")
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    rep_path = os.path.join(REPORTS_DIR, "classification_report.txt")
    
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Model Confusion Matrix", use_container_width=True)
        else:
            st.info("Confusion matrix plot not found. Run model evaluation to generate.")
    with col_e2:
        if os.path.exists(rep_path):
            with open(rep_path, "r") as f:
                st.text_area("Classification Report Summary", f.read(), height=350)
        else:
            st.info("Classification report not found. Run model evaluation to generate.")

# ----------------- PAGE 3: ACTION INFERENCE HUB -----------------
elif page == "Action Inference Hub":
    st.header("⚡ Action Inference Hub")
    
    # Check model exists
    if not os.path.exists(BEST_MODEL_PATH):
        st.warning("⚠️ No trained model weights found at models/weights/best_model.pt. You need to train the model first.")
        
    inf_mode = st.radio("Choose media type:", ["Image Action Detection", "Video Action Detection"])
    
    # Initialize Detector
    detector = None
    if os.path.exists(BEST_MODEL_PATH):
        try:
            detector = HumanActionDetector(model_path=BEST_MODEL_PATH, backbone="mobilenet_v3_small")
        except Exception as e:
            st.error(f"Error loading model: {e}")
            
    # --- Image Inference ---
    if inf_mode == "Image Action Detection":
        st.write("Upload an image and the system will classify the human action using the trained PyTorch model.")

        uploaded_file = st.file_uploader("📂 Upload an Image...", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")

            # Use absolute temp path to avoid cv2.imread returning None
            temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
            os.makedirs(temp_dir, exist_ok=True)
            temp_path = os.path.join(temp_dir, uploaded_file.name)
            image.save(temp_path)

            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.image(image, caption="📸 Uploaded Image", use_container_width=True)

            with col_img2:
                if detector is not None:
                    with st.spinner("🔍 Classifying action..."):
                        frame = cv2.imread(temp_path)

                        if frame is None:
                            st.error("❌ Could not read the uploaded image. Please try a JPG or PNG file.")
                        else:
                            # Use predict_image() — always infers, no frame-skip logic
                            annotated_frame, label, confidence, probs = detector.predict_image(frame)

                            # Convert BGR → RGB for Streamlit display
                            annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                            st.image(annotated_rgb, caption="✅ Classified Image", use_container_width=True)

                            if label:
                                # Styled result banner
                                st.markdown(f"""
                                <div style="background:linear-gradient(135deg,#1e3c72,#2a5298);
                                            border-radius:10px;padding:1rem 1.4rem;margin-top:0.8rem;">
                                  <div style="font-size:1.5rem;font-weight:800;color:#fff;">
                                    🎯 {label.upper().replace('_',' ')}
                                  </div>
                                  <div style="color:#a0d8ef;font-size:1rem;margin-top:0.3rem;">
                                    Confidence: {confidence*100:.1f}%
                                  </div>
                                </div>
                                """, unsafe_allow_html=True)

                                # All class probabilities
                                st.markdown("#### 📊 Class Probabilities")
                                sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
                                for cls_n, prob_v in sorted_probs:
                                    col_a, col_b = st.columns([3, 1])
                                    with col_a:
                                        st.progress(float(prob_v), text=cls_n.upper().replace("_", " "))
                                    with col_b:
                                        st.write(f"`{prob_v*100:.1f}%`")
                            else:
                                st.warning("⚠️ Model could not classify this image with sufficient confidence.")
                else:
                    st.error("❌ Model weights not found. Please train the model first.")

            # Cleanup temp file
            try:
                os.remove(temp_path)
            except Exception:
                pass
                
    # --- Video Inference ---
    elif inf_mode == "Video Action Detection":
        st.write("Upload a video file, and the system will process frames, run action classification, and generate an annotated video.")
        
        uploaded_video = st.file_uploader("Upload a Video...", type=["mp4", "avi", "mov"])
        
        if uploaded_video is not None:
            # Save video to temp folder
            os.makedirs("temp", exist_ok=True)
            temp_video_path = os.path.join("temp", uploaded_video.name)
            with open(temp_video_path, "wb") as f:
                f.write(uploaded_video.read())
                
            st.video(temp_video_path)
            
            # Processing Trigger
            if st.button("🎬 Process Video actions"):
                if detector is not None:
                    # Setup progress bar
                    st.write("Processing video... This might take a moment depending on the video length.")
                    prog_bar = st.progress(0.0)
                    prog_text = st.empty()
                    
                    def video_prog_cb(current, total):
                        prog_bar.progress(current / total)
                        prog_text.markdown(f"Processed **{current}** / **{total}** frames...")
                        
                    with st.spinner("Processing video frames..."):
                        out_path = process_video_file(
                            temp_video_path,
                            model_path=BEST_MODEL_PATH,
                            progress_callback=video_prog_cb
                        )
                        
                    if out_path and os.path.exists(out_path):
                        st.success("🎉 Video processing completed!")
                        
                        # Open and enable download button
                        with open(out_path, "rb") as file:
                            st.download_button(
                                label="📥 Download Processed Video",
                                data=file,
                                file_name=f"detected_{uploaded_video.name}",
                                mime="video/mp4"
                            )
                    else:
                        st.error("Failed to generate processed video.")
                else:
                    st.error("Predictor engine could not start because model weights are missing.")
                    
            # Cleanup temp video
            try:
                os.remove(temp_video_path)
            except:
                pass

# ----------------- PAGE 4: WEBCAM LAUNCHER -----------------
elif page == "Real-Time Webcam Launcher":
    st.header("📹 Real-Time Live Webcam Detection")
    
    st.markdown("""
    Because Streamlit runs in a web browser sandbox, capturing local computer cameras directly inside a default Streamlit window can be slow and requires complex WebRTC configurations.
    
    Instead, you can run a **native, high-performance local camera window** directly using OpenCV!
    """)
    
    st.info("""
    ### ⚙️ How to Launch the Webcam Feed
    
    1. **Using the command line**: Open your terminal in the project directory and run:
       ```bash
       python main.py --webcam
       ```
    2. **Using the button below**: Click the button below to launch the webcam window on your screen.
    3. **How to exit**: When the window opens, select it and **press the 'Q' key** on your keyboard to close the stream.
    """)
    
    launch_btn = st.button("🎥 Launch Local Webcam Window")
    
    if launch_btn:
        if not os.path.exists(BEST_MODEL_PATH):
            st.error("⚠️ Model weights best_model.pt not found. Train the model first.")
        else:
            st.warning("⏳ Launching webcam stream... Close the window by pressing the 'Q' key on your keyboard.")
            from detection.webcam_detection import start_webcam_detection
            # Run webcam detection locally
            start_webcam_detection(model_path=BEST_MODEL_PATH)
            st.success("Webcam stream closed.")
