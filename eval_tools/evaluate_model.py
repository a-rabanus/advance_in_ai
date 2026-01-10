import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader
from detectron2.modeling.test_time_augmentation import GeneralizedRCNNWithTTA
from tqdm import tqdm

# --- CONFIGURATION ---
VAL_JSON = "datasets/deepfashion2/val_coco.json"
VAL_IMAGES = "datasets/deepfashion2/validation/image"
OUTPUT_DIR = "output"
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.5  # Overlap required to consider a match
# ---------------------

def setup_cfg():
    cfg = get_cfg()
    # 1. Load the model architecture defaults first
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    
    # 2. THEN overwrite with your settings
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 14
    cfg.MODEL.WEIGHTS = os.path.join(OUTPUT_DIR, "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONFIDENCE_THRESHOLD
    cfg.DATASETS.TEST = ("fashion_val",)
    
    # 3. FORCE Workers to 0 (Must be after merge_from_file)
    cfg.DATALOADER.NUM_WORKERS = 0
    return cfg

def generate_confusion_matrix(predictor, dataset_name, classes):
    print("Generating Confusion Matrix... (This may take a moment)")
    dataset_dicts = DatasetCatalog.get(dataset_name)
    
    y_true = []
    y_pred = []
    
    for d in tqdm(dataset_dicts):
        im = cv2.imread(d["file_name"])
        outputs = predictor(im)
        
        # Get Predictions
        pred_instances = outputs["instances"].to("cpu")
        pred_boxes = pred_instances.pred_boxes
        pred_classes = pred_instances.pred_classes.numpy()
        
        # Get Ground Truth
        gt_boxes = [ann["bbox"] for ann in d["annotations"]]
        # Convert COCO xywh to xyxy
        gt_boxes_xyxy = []
        for box in gt_boxes:
            gt_boxes_xyxy.append([box[0], box[1], box[0]+box[2], box[1]+box[3]])
        gt_classes = [ann["category_id"] for ann in d["annotations"]]
        
        # Match Predictions to GT
        if len(gt_boxes) == 0:
            # All preds are false positives (background)
            for _ in pred_classes:
                y_true.append(0) # 0 is background in our map
                y_pred.append(pred_classes[_]) # This logic needs index, simplified below
            continue

        from detectron2.structures import Boxes, pairwise_iou
        iou_matrix = pairwise_iou(Boxes(gt_boxes_xyxy), pred_boxes)
        
        # Simple greedy matching
        matched_gt = set()
        for pred_idx, pred_class in enumerate(pred_classes):
            # Find best GT match for this prediction
            best_iou = 0
            best_gt_idx = -1
            
            if len(gt_boxes) > 0:
                vals, indices = iou_matrix[:, pred_idx].topk(1)
                best_iou = vals[0].item()
                best_gt_idx = indices[0].item()
            
            if best_iou > IOU_THRESHOLD:
                # We have a match (True Positive or Classification Error)
                y_true.append(gt_classes[best_gt_idx])
                y_pred.append(pred_class)
                matched_gt.add(best_gt_idx)
            else:
                # False Positive (Model saw something, but nothing is there)
                y_true.append(0) # Background
                y_pred.append(pred_class)

        # False Negatives (Model missed these GTs)
        for i, gt_class in enumerate(gt_classes):
            if i not in matched_gt:
                y_true.append(gt_class)
                y_pred.append(0) # Background

    # Plotting
    # Filter 0 (background) if you only want to see class confusion, 
    # but keeping it shows missed detections.
    
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.ylabel('Actual (Ground Truth)')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    print(f"Confusion Matrix saved to {OUTPUT_DIR}/confusion_matrix.png")

if __name__ == "__main__":
    # 1. Register Validation Set
    try:
        register_coco_instances("fashion_val", {}, VAL_JSON, VAL_IMAGES)
    except AssertionError:
        print("Dataset already registered.")

    cfg = setup_cfg()
    predictor = DefaultPredictor(cfg)

    # 2. Run Standard COCO Evaluation (mAP)
    # This gives you the official "Score" of the model
    evaluator = COCOEvaluator("fashion_val", output_dir=OUTPUT_DIR)
    val_loader = build_detection_test_loader(cfg, "fashion_val", batch_size=6, num_workers=4)
    inference_on_dataset(predictor.model, val_loader, evaluator)

    # 3. Generate Confusion Matrix
    # We include "Background" as class 0 to capture false positives/negatives
    class_names = ["Background", "short_sleeve", "long_sleeve", "short_outwear", 
                   "long_outwear", "vest", "sling", "shorts", "trousers", "skirt", 
                   "short_dress", "long_dress", "vest_dress", "sling_dress"]
    
    generate_confusion_matrix(predictor, "fashion_val", class_names)