# Human Vulnerable Action Detection System

A Python-based AI application that runs human pedestrian detection and classifies human actions (normal vs. vulnerable, such as using a laptop, texting, sleeping, eating, drinking, fighting, running, and sitting) using PyTorch, OpenCV, and Streamlit.


An AI-powered Human Vulnerable Action Detection System built using Python, PyTorch, OpenCV, and Streamlit. It detects pedestrians and classifies human activities such as texting, sleeping, eating, drinking, fighting, running, and sitting. The system supports real-time webcam monitoring, image and video analysis, and an interactive dashboard for model training and performance evaluation. Designed to support intelligent surveillance and enhance public safety through computer vision.

## 🚀 Features

- **Multi-Class Action Classifier**: Uses a PyTorch deep classification network with a pre-trained backbone (`MobileNetV3` or `ResNet18`) trained on human actions.
- **Pedestrian Localization**: Integrates OpenCV HOG (Histogram of Oriented Gradients) Person Detector to detect and crop individuals before classification. If no human is detected, it classifies the overall frame.
- **Visual Analytics**: Interactive, premium Streamlit dashboard to manage the dataset splits, train the model with live training progress charts, and evaluate metrics.
- **File Inference**: Process and annotate single static images or full videos (outputs saved to `output/` directory).
- **Live Webcam Stream**: A native high-performance webcam classifier window running at camera frame rates.

---

## 📂 Project Directory Structure

```
Human_Vulnerable_Action_Detection/
│
├── app.py                          # Main Streamlit dashboard web application
├── main.py                         # CLI orchestration file
├── requirements.txt                # Python libraries
├── README.md                       # Project documentation
├── config.py                       # Configuration variables
├── .gitignore
│
├── Dataset/                        # Raw images divided by class
│   ├── drinking/
│   ├── eating/
│   ├── fighting/
│   ├── running/
│   ├── sitting/
│   ├── sleeping/
│   ├── texting/
│   └── using_laptop/
│
├── dataset/                        # Structured split dataset (Auto-generated)
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   ├── model.py                    # PyTorch model definition
│   ├── train_model.py              # Model training script
│   ├── predict.py                  # Predictor class/helper
│   └── weights/                    # Saved model checkpoints
│       ├── best_model.pt
│       └── last_model.pt
│
├── preprocessing/
│   ├── dataset_split.py            # Splits Dataset/ into train/val/test
│   ├── augmentation.py             # torchvision data augmentations
│   ├── image_preprocessing.py      # Preprocesses frames to PyTorch tensors
│   └── frame_extractor.py          # Extracts frame images from videos
│
├── detection/
│   ├── action_classifier.py        # Pedestrian detector + action classification coordinator
│   ├── image_detection.py          # Process individual static images
│   ├── video_detection.py          # Process video file frames
│   └── webcam_detection.py         # Real-time local webcam stream window
│
├── utils/
│   ├── helper.py                   # Time and format helpers
│   ├── visualization.py            # Plots learning curves and overlays bounding boxes
│   ├── logger.py                   # Rotating logs handler
│   └── metrics.py                  # Confusion matrix and classification report evaluator
│
└── output/                         # Project run artifacts (Auto-generated)
    ├── detected_images/
    ├── detected_videos/
    ├── reports/
    └── logs/
```

---

## 🛠️ Installation & Setup

1. **Verify your Python installation** (Python 3.8+ recommended, compatible with Python 3.13):
   ```bash
   python --version
   ```

2. **Install requirements**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: If you run on a CPU-only machine, we recommend using the CPU-optimized version of PyTorch for faster download and operation:*
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install opencv-python
   ```

---

## 💻 How to Run the App (Streamlit Dashboard)

To start the interactive web application, run:
```bash
streamlit run app.py
```
This launches a browser page where you can:
- Shuffle and split your raw images.
- Train the model using the **Live Training Monitor** with real-time accuracy and loss plots.
- Test predictions on uploaded images and video files.
- Launch the local webcam window directly.

---

## ⚙️ How to Use the Command-Line Interface (main.py)

The project includes `main.py` which provides a simple CLI interface for all system functions:

### 1. Split the raw dataset:
```bash
python main.py --split
```
This distributes the raw images inside `Dataset/` into `dataset/train/`, `dataset/validation/`, and `dataset/test/` splits (80% train, 10% val, 10% test).

### 2. Train the action classifier:
```bash
python main.py --train --epochs 10 --batch-size 16 --backbone mobilenet_v3_small
```

### 3. Evaluate the model performance:
```bash
python main.py --evaluate --model-path models/weights/best_model.pt
```
Generates a confusion matrix heatmap image and a detailed classification text report under `output/reports/`.

### 4. Classify action in an image:
```bash
python main.py --image path/to/sample.jpg
```
Saves the annotated image under `output/detected_images/`.

### 5. Classify actions in a video:
```bash
python main.py --video path/to/sample.mp4
```
Saves the annotated video under `output/detected_videos/`.

### 6. Run live webcam feed classification:
```bash
python main.py --webcam
```
Opens a high-performance local window showing real-time camera feeds with labeled boxes. Press **'q'** inside the window to exit.
