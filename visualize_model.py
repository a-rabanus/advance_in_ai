import cv2
import json
import matplotlib.pyplot as plt
import os
import random
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog

# --- CONFIGURATION ---
# Path to a specific image you want to test. 
# If None, it picks a random one from your training folder.
TEST_IMAGE_PATH = None 
TRAIN_IMAGE_DIR = "datasets/deepfashion2/train/image"
OUTPUT_DIR = "output"
# ---------------------

def plot_training_curves(metrics_file):
    """
    Reads the metrics.json and plots the loss curve to show convergence.
    """
    if not os.path.exists(metrics_file):
        print(f"No metrics file found at {metrics_file}")
        return

    iterations = []
    losses = []

    with open(metrics_file, 'r') as f:
        for line in f:
            log = json.loads(line)
            if "total_loss" in log:
                iterations.append(log["iteration"])
                losses.append(log["total_loss"])

    plt.figure(figsize=(10, 6))
    plt.plot(iterations, losses, label="Total Loss")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Progress")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    output_path = os.path.join(OUTPUT_DIR, "loss_curve.png")
    plt.savefig(output_path)
    print(f"[1/2] Loss curve saved to: {output_path}")

def visualize_prediction():
    """
    Runs the trained model on an image and saves the visualized result.
    """
    # 1. Select Image
    if TEST_IMAGE_PATH:
        img_path = TEST_IMAGE_PATH
    else:
        # Pick random image from dataset
        all_images = [f for f in os.listdir(TRAIN_IMAGE_DIR) if f.endswith(".jpg")]
        if not all_images:
            print("No images found to test.")
            return
        img_path = os.path.join(TRAIN_IMAGE_DIR, random.choice(all_images))
    
    print(f"Testing on image: {img_path}")
    im = cv2.imread(img_path)

    # 2. Setup Model
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 14  # Must match training
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # Confidence threshold (50%)
    cfg.MODEL.WEIGHTS = os.path.join(OUTPUT_DIR, "model_final.pth")
    cfg.MODEL.DEVICE = "cuda" # or "cpu"

    predictor = DefaultPredictor(cfg)
    
    # 3. Inference
    outputs = predictor(im)

    # 4. Define Metadata (So it shows "Skirt" instead of "Class 9")
    # DeepFashion2 Class Names (Indices 1-13)
    thing_classes = [
        "unused", # 0 is background/unused in your mapping
        "short_sleeved_shirt", "long_sleeved_shirt", "short_sleeved_outwear", 
        "long_sleeved_outwear", "vest", "sling", "shorts", "trousers", "skirt", 
        "short_sleeved_dress", "long_sleeved_dress", "vest_dress", "sling_dress"
    ]
    
    # Create a dummy metadata catalog for visualization
    metadata = MetadataCatalog.get("my_test_set")
    metadata.thing_classes = thing_classes

    # 5. Visualize
    v = Visualizer(im[:, :, ::-1], metadata=metadata, scale=1.2, instance_mode=ColorMode.IMAGE_BW)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))

    # 6. Save
    result_path = os.path.join(OUTPUT_DIR, "prediction_result.jpg")
    cv2.imwrite(result_path, out.get_image()[:, :, ::-1])
    print(f"[2/2] Visualization saved to: {result_path}")
    print("      (Open this file to see your model's skills!)")

if __name__ == "__main__":
    # Part 1: See the math
    plot_training_curves(os.path.join(OUTPUT_DIR, "metrics.json"))
    
    # Part 2: See the magic
    visualize_prediction()