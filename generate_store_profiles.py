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
DATASET_DIR = "datasets/style_references" # Expected: datasets/store_profiles/ZARA_Formal/image.jpg
OUTPUT_MODEL = "output/web_style_classifier.pkl"
OUTPUT_SCALER = "output/web_style_scaler.pkl"
FASHION_MODEL = "output/model_final.pth"
CONFIDENCE = 0.5
IOU_THRESHOLD = 0.5

# --- ANATOMY & LOGIC ---
KP = {
    "NOSE": 0, "L_EYE": 1, "R_EYE": 2, "L_EAR": 3, "R_EAR": 4,
    "L_SHOULDER": 5, "R_SHOULDER": 6, "L_ELBOW": 7, "R_ELBOW": 8,
    "L_WRIST": 9, "R_WRIST": 10, "L_HIP": 11, "R_HIP": 12,
    "L_KNEE": 13, "R_KNEE": 14, "L_ANKLE": 15, "R_ANKLE": 16
}

# Used for refining detections before vectorization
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
# Maps class_id to score impact (Formal vs Casual)
# Scale: 0.0 (Neutral) to 1.0 (Strong indicator)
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
        """ Copied from Fusion Logic """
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

    def refine_class(self, original_class, mask, keypoints):
        """ Copied from Fusion Logic - ensures we vectorizing the CORRECT item """
        if original_class not in CLOTHING_ANATOMY: return original_class
        
        rules = CLOTHING_ANATOMY[original_class]
        current_group = rules["group"]
        
        orig_req = self.check_joints(mask, keypoints, rules["req"]) if rules["req"] else True
        orig_forbid = self.check_joints(mask, keypoints, rules["forbid"]) if rules["forbid"] else False
        
        if orig_req and not orig_forbid: return original_class

        for class_id, r in CLOTHING_ANATOMY.items():
            if r["group"] != current_group: continue
            if class_id == original_class: continue
            cand_req = self.check_joints(mask, keypoints, r["req"]) if r["req"] else True
            cand_forbid = self.check_joints(mask, keypoints, r["forbid"]) if r["forbid"] else False
            if cand_req and not cand_forbid: return class_id
            
        return original_class

    def extract_style_vector(self, image, boxes, classes, masks):
        """
        Calculates the 12-Dimension Vector for a single outfit (image)
        """
        # Feature Containers
        formal_score = 0.0
        casual_score = 0.0
        skin_exp = 0.0
        
        # Color Accumulators
        total_pixels = 0
        avg_h_sin = 0.0
        avg_h_cos = 0.0
        avg_s = 0.0
        avg_v = 0.0
        
        item_count = len(classes)
        has_top_layer = 0
        has_bottom_long = 0
        has_long_sleeve = 0
        
        # Convert image to HSV once
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        for i, cls_id in enumerate(classes):
            mask = masks[i]
            
            # 1. Semantic Features
            formal_score += FORMAL_WEIGHTS.get(cls_id, 0.0)
            casual_score += CASUAL_WEIGHTS.get(cls_id, 0.0)
            skin_exp += SKIN_EXPOSURE_WEIGHTS.get(cls_id, 0.0)
            
            if cls_id in [3, 4]: has_top_layer = 1 # Outwear
            if cls_id in [4, 8, 11]: has_bottom_long = 1 # Trousers, Long Dress, Long Outwear
            if cls_id in [2, 4]: has_long_sleeve = 1 # Long Sleeves
            
            # 2. Color Features
            # Mask out the clothing item
            masked_pixels = hsv_image[mask > 0]
            if len(masked_pixels) > 0:
                # Downsample for speed
                if len(masked_pixels) > 1000: masked_pixels = masked_pixels[::10]
                
                # Normalize HSV [0-179, 0-255, 0-255] -> [0-2pi, 0-1, 0-1]
                h = masked_pixels[:, 0] * (2 * np.pi / 180.0)
                s = masked_pixels[:, 1] / 255.0
                v = masked_pixels[:, 2] / 255.0
                
                # Circular Mean for Hue
                avg_h_sin += np.sum(np.sin(h))
                avg_h_cos += np.sum(np.cos(h))
                avg_s += np.sum(s)
                avg_v += np.sum(v)
                total_pixels += len(masked_pixels)

        # Normalize Features
        if total_pixels > 0:
            avg_h_sin /= total_pixels
            avg_h_cos /= total_pixels
            avg_s /= total_pixels
            avg_v /= total_pixels
        
        # Color Variety: Standard Deviation of Hue would be better, but for now 
        # we can use saturation variance as a proxy for "Vividness variety".
        # Simplified: Just 0/1 based on item count for now, or assume 0.5 default.
        color_variety = 0.5 
        contrast = 0.5 # Placeholder, requires pixelwise std dev
        
        # Construct Vector (Order matters!)
        # [0] Formal, [1] Casual, [2] Skin, [3] H_sin, [4] H_cos, [5] S, [6] V, 
        # [7] Variety, [8] Contrast, [9] TopLayer, [10] BotLen, [11] Complexity, [12] SleeveLen
        
        vector = [
            formal_score, casual_score, skin_exp,
            avg_h_sin, avg_h_cos, avg_s, avg_v,
            color_variety, contrast,
            float(has_top_layer), float(has_bottom_long), float(item_count), float(has_long_sleeve)
        ]
        
        return np.array(vector)

    def process_dataset(self):
        X = [] # Vectors
        y = [] # Labels (Folder Names)
        
        # Walk through folders
        subfolders = [f.path for f in os.scandir(DATASET_DIR) if f.is_dir()]
        print(f"Found {len(subfolders)} style profiles: {[os.path.basename(s) for s in subfolders]}")
        
        for folder in subfolders:
            label = os.path.basename(folder)
            images = glob.glob(os.path.join(folder, "*.*"))
            
            print(f"Processing {label} ({len(images)} images)...")
            
            for img_path in tqdm(images):
                im = cv2.imread(img_path)
                if im is None: continue
                
                # AI Inference
                out_f = self.pred_fashion(im)["instances"].to("cpu")
                out_p = self.pred_pose(im)["instances"].to("cpu")
                
                if len(out_f) == 0: continue
                
                # Get Skeleton (for logic refinement)
                pose_kps = None
                if len(out_p) > 0:
                    pose_kps = out_p.pred_keypoints[np.argmax(out_p.pred_boxes.area().numpy())].numpy()
                
                # NMS Cleanup
                keep = batched_nms(out_f.pred_boxes.tensor, out_f.scores, out_f.pred_classes, IOU_THRESHOLD)
                out_f = out_f[keep]
                
                # Extract Data for Vectorizer
                classes_raw = out_f.pred_classes.numpy() + 1 # 1-based
                masks = out_f.pred_masks.numpy()
                
                # Refine Classes
                classes_refined = []
                final_masks = []
                
                for i, cls in enumerate(classes_raw):
                    if pose_kps is not None:
                        cls = self.refine_class(cls, masks[i], pose_kps)
                    classes_refined.append(cls)
                    final_masks.append(masks[i])
                
                # Calculate Vector
                vec = self.extract_style_vector(im, None, classes_refined, final_masks)
                
                X.append(vec)
                y.append(label)

        return np.array(X), np.array(y)

# --- EXECUTION ---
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
    
    # Scale Data (Important for KNN so 'Formal Score' doesn't outweigh 'Color')
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Classifier
    # n_neighbors=3 allows for very specific matching. 
    # If a brand has diverse styles, it will match the closest specific image.
    clf = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    clf.fit(X_scaled, y)
    
    # Save Everything
    with open(OUTPUT_MODEL, 'wb') as f:
        pickle.dump(clf, f)
    with open(OUTPUT_SCALER, 'wb') as f:
        pickle.dump(scaler, f)
        
    print(f"Successfully saved Model to {OUTPUT_MODEL}")
    print(f"Successfully saved Scaler to {OUTPUT_SCALER}")