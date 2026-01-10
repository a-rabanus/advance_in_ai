# ANON-AD: Intelligent Privacy-First Ads

A context-aware digital signage system that profiles the fashion aesthetic of a subject in real-time without using biometric data. The system utilizes a custom "Skeleton-Mask Fusion" logic to validate object detection using pose estimation, extracts a 13-dimensional style vector, and recommends specific retail brands using a K-Nearest Neighbors (KNN) classifier.

## System Architecture

The project consists of two decoupled components communicating via ZeroMQ:
1.  **The Brain (`live_store_recommender.py`)**: Handles inference (Detectron2), Logic Fusion, Style Vectorization, and Decision Making.
2.  **The Face (`smart_billboard.py`)**: Handles the graphical interface, asset management, and smooth transitions.

## Prerequisites

* **OS**: Linux (Ubuntu 20.04+ recommended) or Windows 10/11 with WSL2.
* **Hardware**: NVIDIA GPU with CUDA support (Recommended for real-time performance).
* **Python**: 3.8+

### Dependencies
Install the required Python packages. Note that Detectron2 requires a version of PyTorch compatible with your CUDA version.

```bash
# Basic requirements
pip install numpy opencv-python pandas tqdm scikit-learn pygame pyzmq selenium undetected-chromedriver

# PyTorch & Detectron2 (Check [https://detectron2.readthedocs.io/](https://detectron2.readthedocs.io/) for specific CUDA versions)
pip install torch torchvision
python -m pip install 'git+[https://github.com/facebookresearch/detectron2.git](https://github.com/facebookresearch/detectron2.git)'

```

## Model Generation & Setup

Due to file size limitations, the trained models are not included in this repository. You must generate them using the provided scripts and datasets.

### 1. Train the Base Fashion Model

This model detects 13 specific clothing categories.

1. **Download DeepFashion2 Dataset**: Request access and download the dataset from the [official DeepFashion2 repository](https://github.com/switchablenorms/DeepFashion2).
2. **Prepare the Data**:
* Place the dataset in `datasets/deepfashion2/`.
* Run the conversion script to format annotations for Detectron2:
```bash
python deepfashion2_to_coco.py

```




3. **Train the Model**:
* Run the training script. This process may take several hours depending on your GPU.
```bash
python train_net.py

```


* **Output**: This will generate `output/model_final.pth`.



### 2. Generate the Style Classifier ("The Brain")

This model maps the visual features of an outfit to a specific store brand.

1. **Create the Store Profile Dataset**:
* You need to gather full-body outfit images representing the brands you wish to recommend.
* Organize them into the following directory structure:


```text
datasets/store_profiles/
├── ZARA/
│   ├── image_01.jpg
│   └── ...
├── HM/
│   ├── image_01.jpg
│   └── ...
└── [Brand_Name]/
    └── ...

```


* *Optional*: Use `scrape_and_filter_v3.py` to automate downloading and filtering images (requires Chrome/Chromium).


2. **Train the Classifier**:
* Run the profile generator. This script extracts style vectors from the images and trains a KNN classifier.
```bash
python generate_store_profiles.py

```


* **Output**: This will generate `output/style_classifier.pkl` and `output/style_scaler.pkl`.



### 3. Prepare Billboard Assets

These are the images displayed to the user when a match is found.

1. Create a folder named `assets/`.
2. Add an image named `IDLE.jpg` (displayed when no subject is detected).
3. Add one image for each brand folder created in Step 2. The filename must match the folder name exactly.
* Example: If you have `datasets/store_profiles/ZARA/`, you must have `assets/ZARA.jpg`.



## Usage

To run the system, execute the following two scripts in separate terminal windows.

**Terminal 1: The Display**
Starts the fullscreen billboard interface.

```bash
python smart_billboard.py

```

**Terminal 2: The Logic**
Starts the camera feed, inference engine, and broadcasts decisions to the display.

```bash
python live_store_recommender.py

```

## Analysis Tools

To validate the separation of style clusters and the accuracy of the fusion logic:

* **Confusion Matrix**: Run `generate_eval_data.py` followed by `visualize_matrix.py` to see how the Skeleton-Mask fusion improves classification accuracy.
* **Cluster Visualization**: Run `analyze_style_profiles.py` to generate t-SNE plots and Radar charts showing the aesthetic differentiation between brands.

## Directory Structure

```text
/
├── assets/                     # UI Images (IDLE.jpg, ZARA.jpg, etc.)
├── datasets/
│   ├── deepfashion2/           # Raw training data for fashion model
│   └── store_profiles/         # Categorized images for style classifier
├── output/                     # Generated models and graphs
│   ├── model_final.pth         # (Generated via train_net.py)
│   ├── style_classifier.pkl    # (Generated via generate_store_profiles.py)
│   └── style_scaler.pkl        # (Generated via generate_store_profiles.py)
├── deepfashion2_to_coco.py     # Data conversion script
├── train_net.py                # Training script for Mask R-CNN
├── generate_store_profiles.py  # Feature extraction and KNN training
├── live_store_recommender.py   # Main Logic / "The Brain"
├── smart_billboard.py          # Main UI / "The Face"
└── README.md

```
