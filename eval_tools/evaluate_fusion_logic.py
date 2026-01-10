import cv2
import json
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.structures import pairwise_iou, Boxes
from detectron2.layers import batched_nms

# --- CONFIGURATION ---
VAL_JSON = "datasets/deepfashion2/val_coco.json"
VAL_IMAGES = "datasets/deepfashion2/validation/image"
FASHION_MODEL = "output/model_final.pth"
CSV_OUTPUT = "output/evaluation_results.csv"
CONFIDENCE = 0.5
IOU_THRESHOLD = 0.5 # For NMS
# ---------------------

# COCO Keypoint Indices
KP = {
    "NOSE": 0, "L_EYE": 1, "R_EYE": 2, "L_EAR": 3, "R_EAR": 4,
    "L_SHOULDER": 5, "R_SHOULDER": 6,
    "L_ELBOW": 7, "R_ELBOW": 8,
    "L_WRIST": 9, "R_WRIST": 10,
    "L_HIP": 11, "R_HIP": 12,
    "L_KNEE": 13, "R_KNEE": 14,
    "L_ANKLE": 15, "R_ANKLE": 16
}

# Anatomy Logic (1-based IDs)
CLOTHING_ANATOMY = {
    # TOPS
    1:  {"name": "Short Sleeve Top",    "req": ["SHOULDER"], "forbid": ["WRIST"], "group": "TOP"},
    2:  {"name": "Long Sleeve Top",     "req": ["SHOULDER", "WRIST"], "forbid": [], "group": "TOP"},
    3:  {"name": "Short Outwear",       "req": ["SHOULDER"], "forbid": ["WRIST"], "group": "OUTWEAR"},
    4:  {"name": "Long Outwear",        "req": ["SHOULDER", "WRIST"], "forbid": [], "group": "OUTWEAR"},
    5:  {"name": "Vest",                "req": ["SHOULDER"], "forbid": ["ELBOW", "WRIST"], "group": "TOP"},
    6:  {"name": "Sling",               "req": [], "forbid": ["SHOULDER", "ELBOW"], "group": "TOP"},
    
    # BOTTOMS
    7:  {"name": "Shorts",              "req": ["HIP"], "forbid": ["ANKLE"], "group": "BOTTOM"},
    8:  {"name": "Trousers",            "req": ["ANKLE"], "forbid": [], "group": "BOTTOM"},
    9:  {"name": "Skirt",               "req": ["HIP"], "forbid": [], "group": "BOTTOM"},
    
    # DRESSES
    10: {"name": "Short Dress",         "req": ["SHOULDER"], "forbid": ["ANKLE"], "group": "DRESS"},
    11: {"name": "Long Dress",          "req": ["SHOULDER", "ANKLE"], "forbid": [], "group": "DRESS"},
    12: {"name": "Vest Dress",          "req": ["SHOULDER"], "forbid": ["ELBOW"], "group": "DRESS"},
    13: {"name": "Sling Dress",         "req": [], "forbid": ["SHOULDER", "ELBOW"], "group": "DRESS"}
}

class FusionEvaluator:
    def __init__(self):
        # 1. Load Fashion Model
        self.cfg_f = get_cfg()
        self.cfg_f.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_f.MODEL.ROI_HEADS.NUM_CLASSES = 14
        self.cfg_f.MODEL.WEIGHTS = FASHION_MODEL
        self.cfg_f.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONFIDENCE
        self.pred_fashion = DefaultPredictor(self.cfg_f)

        # 2. Load Pose Model
        self.cfg_p = get_cfg()
        self.cfg_p.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_p.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
        self.cfg_p.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        self.pred_pose = DefaultPredictor(self.cfg_p)

    def filter_detections(self, instances):
        """ Removes duplicates using NMS """
        if len(instances) == 0: return instances
        keep = batched_nms(
            instances.pred_boxes.tensor, 
            instances.scores, 
            instances.pred_classes, 
            IOU_THRESHOLD
        )
        return instances[keep]

    def check_joints(self, mask, keypoints, joint_names):
        """ Checks if specific joints are inside the clothing mask """
        for name in joint_names:
            for side in ["L_", "R_"]:
                full_name = side + name
                if full_name not in KP: continue 
                
                idx = KP[full_name]
                x, y, vis = keypoints[idx]
                
                if vis > 0.05:
                    ix, iy = int(x), int(y)
                    if 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1]:
                        if mask[iy, ix]: return True
        return False

    def refine_class(self, original_class_1based, mask, keypoints):
        """ Applies geometric logic to switch classes """
        if original_class_1based not in CLOTHING_ANATOMY:
            return original_class_1based, "No Rules"

        rules = CLOTHING_ANATOMY[original_class_1based]
        current_group = rules["group"]
        
        # 1. Check validity of original prediction
        orig_req = self.check_joints(mask, keypoints, rules["req"]) if rules["req"] else True
        orig_forbid = self.check_joints(mask, keypoints, rules["forbid"]) if rules["forbid"] else False
        
        if orig_req and not orig_forbid:
            return original_class_1based, "Confirmed"

        # 2. Find better candidate in same group
        for class_id, r in CLOTHING_ANATOMY.items():
            if r["group"] != current_group: continue
            if class_id == original_class_1based: continue
            
            cand_req = self.check_joints(mask, keypoints, r["req"]) if r["req"] else True
            cand_forbid = self.check_joints(mask, keypoints, r["forbid"]) if r["forbid"] else False
            
            if cand_req and not cand_forbid:
                name = CLOTHING_ANATOMY[class_id]['name']
                return class_id, f"Switched to {name}"

        return original_class_1based, "Geometry Mismatch"

def generate_csv():
    print("Loading Dataset...")
    with open(VAL_JSON, 'r') as f:
        coco_val = json.load(f)

    img_map = {img['id']: img for img in coco_val['images']}
    ann_map = {}
    for ann in coco_val['annotations']:
        img_id = ann['image_id']
        if img_id not in ann_map: ann_map[img_id] = []
        ann_map[img_id].append(ann)

    evaluator = FusionEvaluator()
    results = []

    print(f"Processing {len(img_map)} images...")
    
    for img_id in tqdm(list(img_map.keys())):
        if img_id not in img_map: continue
        img_info = img_map[img_id]
        path = os.path.join(VAL_IMAGES, img_info['file_name'])
        if not os.path.exists(path): continue
        
        im = cv2.imread(path)
        if im is None: continue

        # 1. Inference
        out_f = evaluator.pred_fashion(im)["instances"]
        out_p = evaluator.pred_pose(im)["instances"]
        
        # 2. Filter Duplicates (NMS) & Move to CPU
        out_f = evaluator.filter_detections(out_f).to("cpu")
        out_p = out_p.to("cpu")
        
        if len(out_f) == 0: continue

        pose_kps = None
        if len(out_p) > 0:
            pose_kps = out_p.pred_keypoints[np.argmax(out_p.pred_boxes.area().numpy())].numpy()

        # 3. Match GT
        gt_anns = ann_map.get(img_id, [])
        if not gt_anns: continue
        
        gt_boxes = [ann['bbox'] for ann in gt_anns]
        gt_boxes_xyxy = [[b[0], b[1], b[0]+b[2], b[1]+b[3]] for b in gt_boxes]
        
        if len(gt_boxes_xyxy) == 0: continue
        
        iou_matrix = pairwise_iou(Boxes(gt_boxes_xyxy), out_f.pred_boxes)
        
        # 4. Analyze Matches
        for i in range(len(out_f)):
            vals, indices = iou_matrix[:, i].topk(1)
            iou = vals[0].item()
            gt_idx = indices[0].item()
            
            if iou < 0.5: continue
            
            gt_class = gt_anns[gt_idx]['category_id']
            pred_class_0 = out_f.pred_classes[i].item()
            pred_class_1 = pred_class_0 + 1 # Convert to 1-13
            pred_mask = out_f.pred_masks[i].numpy()
            
            # Apply Fusion Logic
            final_class = pred_class_1
            outcome = "No Skeleton"
            
            if pose_kps is not None:
                final_class, outcome = evaluator.refine_class(pred_class_1, pred_mask, pose_kps)
            
            results.append({
                "image_id": img_id,
                "ground_truth": gt_class,
                "baseline_pred": pred_class_1,
                "fusion_pred": final_class,
                "logic_outcome": outcome  # The new column
            })

    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(CSV_OUTPUT, index=False)
    print(f"Done! Data saved to {CSV_OUTPUT}")

if __name__ == "__main__":
    generate_csv()