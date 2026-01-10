import cv2
import numpy as np
import os
import glob
import pickle
import pandas as pd
from tqdm import tqdm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.layers import batched_nms
import torch

# --- CONFIGURATION ---
DATASET_DIR = "datasets/store_profiles"
OUTPUT_MODEL = "output/style_classifier.pkl"
OUTPUT_SCALER = "output/style_scaler.pkl"
FASHION_MODEL = "output/model_final.pth"
CONFIDENCE = 0.5
IOU_THRESHOLD = 0.5

# --- NEW: FILTERING LOGIC ---
# Only detections with these statuses will be used to build the store profile.
FILTER_OUTCOMES = [
    "Confirmed",            # Logic matches anatomy
    "No Rules",             # Items like Vest/Skirt with no strict rules
    # "Geometry Mismatch",  # Exclude bad detections
    # "No Skeleton",        # Exclude if pose model failed
    # "Switched"            # (User commented out: Exclude corrections)
]

# --- ANATOMY & LOGIC ---
KP = {
    "NOSE": 0, "L_EYE": 1, "R_EYE": 2, "L_EAR": 3, "R_EAR": 4,
    "L_SHOULDER": 5, "R_SHOULDER": 6, "L_ELBOW": 7, "R_ELBOW": 8,
    "L_WRIST": 9, "R_WRIST": 10, "L_HIP": 11, "R_HIP": 12,
    "L_KNEE": 13, "R_KNEE": 14, "L_ANKLE": 15, "R_ANKLE": 16
}

CLOTHING_ANATOMY = {
    1:  {"name": "Short Sleeve Top",    "req": ["SHOULDER"], "forbid": ["WRIST"], "group": "TOP"},
    2:  {"name": "Long Sleeve Top",     "req": ["SHOULDER", "WRIST"], "forbid": [], "group": "TOP"},
    3:  {"name": "Short Outwear",       "req": ["SHOULDER"], "forbid": ["WRIST"], "group": "OUTWEAR"},
    4:  {"name": "Long Outwear",        "req": ["SHOULDER", "WRIST"], "forbid": [], "group": "OUTWEAR"},
    5:  {"name": "Vest",                "req": ["SHOULDER"], "forbid": ["ELBOW", "WRIST"], "group": "TOP"},
    6:  {"name": "Sling",               "req": [], "forbid": ["SHOULDER", "ELBOW"], "group": "TOP"},
    7:  {"name": "Shorts",              "req": ["HIP"], "forbid": ["ANKLE"], "group": "BOTTOM"},
    8:  {"name": "Trousers",            "req": ["ANKLE"], "forbid": [], "group": "BOTTOM"},
    9:  {"name": "Skirt",               "req": ["HIP"], "forbid": [], "group": "BOTTOM"},
    10: {"name": "Short Dress",         "req": ["SHOULDER"], "forbid": ["ANKLE"], "group": "DRESS"},
    11: {"name": "Long Dress",          "req": ["SHOULDER", "ANKLE"], "forbid": [], "group": "DRESS"},
    12: {"name": "Vest Dress",          "req": ["SHOULDER"], "forbid": ["ELBOW"], "group": "DRESS"},
    13: {"name": "Sling Dress",         "req": [], "forbid": ["SHOULDER", "ELBOW"], "group": "DRESS"}
}

# --- STYLE WEIGHTS ---
FORMAL_WEIGHTS = {2: 0.5, 4: 1.0, 8: 0.8, 11: 1.0, 3: 0.5} 
CASUAL_WEIGHTS = {1: 0.5, 6: 1.0, 7: 1.0, 13: 1.0, 5: 0.5, 12: 0.5}
SKIN_EXPOSURE_WEIGHTS = {6: 1.0, 7: 0.8, 13: 1.0, 10: 0.5, 1: 0.3}

class StyleProfileGenerator:
    def __init__(self):
        print("Loading AI Models...")
        self.cfg_f = get_cfg()
        self.cfg_f.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_f.MODEL.ROI_HEADS.NUM_CLASSES = 14
        self.cfg_f.MODEL.WEIGHTS = FASHION_MODEL
        self.cfg_f.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONFIDENCE
        self.pred_fashion = DefaultPredictor(self.cfg_f)

        self.cfg_p = get_cfg()
        self.cfg_p.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_p.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
        self.cfg_p.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.6
        self.pred_pose = DefaultPredictor(self.cfg_p)

    def check_joints(self, mask, keypoints, joint_names):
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

    # UPDATED: Returns (class_id, status, note) now
    def refine_class(self, original_class, mask, keypoints):
        if original_class not in CLOTHING_ANATOMY: 
            return original_class, "No Rules", "Standard"
        
        rules = CLOTHING_ANATOMY[original_class]
        current_group = rules["group"]
        
        orig_req = self.check_joints(mask, keypoints, rules["req"]) if rules["req"] else True
        orig_forbid = self.check_joints(mask, keypoints, rules["forbid"]) if rules["forbid"] else False
        
        if orig_req and not orig_forbid: 
            return original_class, "Confirmed", ""

        for class_id, r in CLOTHING_ANATOMY.items():
            if r["group"] != current_group: continue
            if class_id == original_class: continue
            cand_req = self.check_joints(mask, keypoints, r["req"]) if r["req"] else True
            cand_forbid = self.check_joints(mask, keypoints, r["forbid"]) if r["forbid"] else False
            if cand_req and not cand_forbid: 
                return class_id, "Switched", f"-> {CLOTHING_ANATOMY[class_id]['name']}"
            
        return original_class, "Geometry Mismatch", "Anatomy Conflict"

    def extract_style_vector(self, image, classes, masks):
        # Feature Containers
        formal_score = 0.0
        casual_score = 0.0
        skin_exp = 0.0
        
        total_pixels = 0
        avg_h_sin = 0.0
        avg_h_cos = 0.0
        avg_s = 0.0
        avg_v = 0.0
        
        item_count = len(classes)
        has_top_layer = 0
        has_bottom_long = 0
        has_long_sleeve = 0
        
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        for i, cls_id in enumerate(classes):
            mask = masks[i]
            
            formal_score += FORMAL_WEIGHTS.get(cls_id, 0.0)
            casual_score += CASUAL_WEIGHTS.get(cls_id, 0.0)
            skin_exp += SKIN_EXPOSURE_WEIGHTS.get(cls_id, 0.0)
            
            if cls_id in [3, 4]: has_top_layer = 1 
            if cls_id in [4, 8, 11]: has_bottom_long = 1 
            if cls_id in [2, 4]: has_long_sleeve = 1 
            
            masked_pixels = hsv_image[mask > 0]
            if len(masked_pixels) > 0:
                if len(masked_pixels) > 1000: masked_pixels = masked_pixels[::10]
                
                h = masked_pixels[:, 0] * (2 * np.pi / 180.0)
                s = masked_pixels[:, 1] / 255.0
                v = masked_pixels[:, 2] / 255.0
                
                avg_h_sin += np.sum(np.sin(h))
                avg_h_cos += np.sum(np.cos(h))
                avg_s += np.sum(s)
                avg_v += np.sum(v)
                total_pixels += len(masked_pixels)

        if total_pixels > 0:
            avg_h_sin /= total_pixels
            avg_h_cos /= total_pixels
            avg_s /= total_pixels
            avg_v /= total_pixels
        
        color_variety = 0.5 
        contrast = 0.5 
        
        vector = [
            formal_score, casual_score, skin_exp,
            avg_h_sin, avg_h_cos, avg_s, avg_v,
            color_variety, contrast,
            float(has_top_layer), float(has_bottom_long), float(item_count), float(has_long_sleeve)
        ]
        
        return np.array(vector)

    def process_dataset(self):
        X = [] 
        y = [] 
        
        subfolders = [f.path for f in os.scandir(DATASET_DIR) if f.is_dir()]
        print(f"Found {len(subfolders)} style profiles: {[os.path.basename(s) for s in subfolders]}")
        
        for folder in subfolders:
            label = os.path.basename(folder)
            images = glob.glob(os.path.join(folder, "*.*"))
            print(f"Processing {label} ({len(images)} images)...")
            
            for img_path in tqdm(images):
                im = cv2.imread(img_path)
                if im is None: continue
                
                out_f = self.pred_fashion(im)["instances"].to("cpu")
                out_p = self.pred_pose(im)["instances"].to("cpu")
                
                if len(out_f) == 0: continue
                
                pose_kps = None
                if len(out_p) > 0:
                    pose_kps = out_p.pred_keypoints[np.argmax(out_p.pred_boxes.area().numpy())].numpy()
                
                keep = batched_nms(out_f.pred_boxes.tensor, out_f.scores, out_f.pred_classes, IOU_THRESHOLD)
                out_f = out_f[keep]
                
                classes_raw = out_f.pred_classes.numpy() + 1 
                masks = out_f.pred_masks.numpy()
                
                # --- NEW FILTERING LOOP ---
                classes_refined = []
                final_masks = []
                
                for i, cls in enumerate(classes_raw):
                    status = "No Skeleton"
                    final_id = cls

                    # 1. Run Refinement
                    if pose_kps is not None:
                        final_id, status, _ = self.refine_class(cls, masks[i], pose_kps)
                    else:
                        # If no skeleton found, checks if we allow "No Skeleton" items
                        if "No Skeleton" not in FILTER_OUTCOMES:
                            continue 
                    
                    # 2. Check Logic Outcome
                    if status in FILTER_OUTCOMES:
                        classes_refined.append(final_id)
                        final_masks.append(masks[i])
                
                # Only process if valid items remain after filtering
                if len(classes_refined) > 0:
                    vec = self.extract_style_vector(im, classes_refined, final_masks)
                    X.append(vec)
                    y.append(label)

        return np.array(X), np.array(y)

if __name__ == "__main__":
    if not os.path.exists(DATASET_DIR):
        print(f"Create folder {DATASET_DIR} and add brand subfolders first!")
        exit()

    gen = StyleProfileGenerator()
    X, y = gen.process_dataset()
    
    if len(X) == 0:
        print("No outfits detected. Check images.")
        exit()

    print(f"Dataset Built. Shape: {X.shape}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clf = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    clf.fit(X_scaled, y)
    
    with open(OUTPUT_MODEL, 'wb') as f:
        pickle.dump(clf, f)
    with open(OUTPUT_SCALER, 'wb') as f:
        pickle.dump(scaler, f)
        
    print(f"Successfully saved Model to {OUTPUT_MODEL}")
    print(f"Successfully saved Scaler to {OUTPUT_SCALER}")