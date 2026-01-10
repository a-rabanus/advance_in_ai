import cv2
import numpy as np
import os
import glob
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.layers import batched_nms
import torch

# --- CONFIGURATION ---
TEST_IMAGES_DIR = "datasets/all_manequins"  # Put 3-5 images here
FASHION_MODEL = "output/model_final.pth"
CONFIDENCE = 0.5
IOU_THRESHOLD = 0.5  # Filter duplicates (NMS)
# ---------------------

# COCO Keypoint Indices (0-16)
KP = {
    "NOSE": 0, "L_EYE": 1, "R_EYE": 2, "L_EAR": 3, "R_EAR": 4,
    "L_SHOULDER": 5, "R_SHOULDER": 6,
    "L_ELBOW": 7, "R_ELBOW": 8,
    "L_WRIST": 9, "R_WRIST": 10,
    "L_HIP": 11, "R_HIP": 12,
    "L_KNEE": 13, "R_KNEE": 14,
    "L_ANKLE": 15, "R_ANKLE": 16
}

# --- CLOTHING ANATOMY DICTIONARY ---
# NOTE: DeepFashion2 classes start at 1. We keep this to match the dataset.
# LOGIC:
# - 'req': The mask MUST cover at least one of these joints.
# - 'forbid': The mask MUST NOT cover any of these joints.
# - 'group': Logic only switches classes within the same group (e.g. Top <-> Top).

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

class LogicTester:
    def __init__(self):
        # 1. Load Fashion Model (Your Trained Model)
        print("Loading Fashion Model...")
        self.cfg_f = get_cfg()
        self.cfg_f.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_f.MODEL.ROI_HEADS.NUM_CLASSES = 14
        self.cfg_f.MODEL.WEIGHTS = FASHION_MODEL
        self.cfg_f.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONFIDENCE
        self.pred_fashion = DefaultPredictor(self.cfg_f)

        # 2. Load Pose Model (Standard Pre-trained COCO Keypoints)
        print("Loading Pose Model...")
        self.cfg_p = get_cfg()
        self.cfg_p.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_p.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
        self.cfg_p.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
        self.pred_pose = DefaultPredictor(self.cfg_p)

    def filter_detections(self, instances):
        """ Removes duplicates using NMS (Non-Maximum Suppression) """
        if len(instances) == 0: return instances
        
        # This keeps only the best box when multiple boxes overlap heavily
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
            # Check both Left and Right (e.g., L_SHOULDER, R_SHOULDER)
            for side in ["L_", "R_"]:
                full_name = side + name
                if full_name not in KP: continue 
                
                idx = KP[full_name]
                x, y, vis = keypoints[idx]
                
                if vis > 0.05: # Only check visible joints
                    ix, iy = int(x), int(y)
                    # Boundary check
                    if 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1]:
                        if mask[iy, ix]: # Pixel is active (inside mask)
                            return True
        return False

    def refine_class(self, original_class_1based, mask, keypoints):
        """ Applies geometric logic to switch classes """
        if original_class_1based not in CLOTHING_ANATOMY:
            return original_class_1based, "No Rules"

        rules = CLOTHING_ANATOMY[original_class_1based]
        current_group = rules["group"]
        
        # 1. Check if the original class is valid
        orig_req = self.check_joints(mask, keypoints, rules["req"]) if rules["req"] else True
        orig_forbid = self.check_joints(mask, keypoints, rules["forbid"]) if rules["forbid"] else False
        
        if orig_req and not orig_forbid:
            return original_class_1based, "Confirmed" # It fits perfectly

        # 2. If invalid, try to find a better fit in the same group
        for class_id, r in CLOTHING_ANATOMY.items():
            if r["group"] != current_group: continue
            if class_id == original_class_1based: continue # Skip self
            
            # Check candidate rules
            cand_req = self.check_joints(mask, keypoints, r["req"]) if r["req"] else True
            cand_forbid = self.check_joints(mask, keypoints, r["forbid"]) if r["forbid"] else False
            
            if cand_req and not cand_forbid:
                return class_id, f"Switched to {CLOTHING_ANATOMY[class_id]['name']}"

        return original_class_1based, "Geometry Mismatch (Kept)"

    def run_test(self):
        images = glob.glob(os.path.join(TEST_IMAGES_DIR, "*.*"))
        print(f"Found {len(images)} images in {TEST_IMAGES_DIR}")

        # Setup resizable window
        cv2.namedWindow("Logic Test", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Logic Test", 1280, 720) 

        for img_path in images:
            im = cv2.imread(img_path)
            if im is None: continue
            
            # Run Inference
            out_f = self.pred_fashion(im)["instances"]
            out_p = self.pred_pose(im)["instances"]
            
            # Filter Duplicates
            out_f = self.filter_detections(out_f).to("cpu")
            out_p = out_p.to("cpu")
            
            vis = im.copy()

            if len(out_p) > 0:
                # Get main person skeleton
                pose_kps = out_p.pred_keypoints[np.argmax(out_p.pred_boxes.area().numpy())].numpy()
                
                # Draw Skeleton Joints
                for i in range(17):
                    x, y, v = pose_kps[i]
                    if v > 0.1:
                        cv2.circle(vis, (int(x), int(y)), 5, (0, 255, 255), -1)

                # Process Clothes
                for i in range(len(out_f)):
                    cls_id_0 = out_f.pred_classes[i].item()
                    cls_id_1 = cls_id_0 + 1 # Convert to 1-based
                    mask = out_f.pred_masks[i].numpy()
                    box = out_f.pred_boxes[i].tensor.numpy()[0]
                    
                    # Run Logic
                    new_id, note = self.refine_class(cls_id_1, mask, pose_kps)
                    
                    # Colors: Green (Good), Red (Changed), Yellow (Warning)
                    color = (0, 255, 0) 
                    if "Switched" in note: color = (0, 0, 255)
                    if "Mismatch" in note: color = (0, 255, 255)

                    # Draw Box & Label
                    cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
                    
                    orig_name = CLOTHING_ANATOMY.get(cls_id_1, {}).get('name', str(cls_id_1))
                    new_name = CLOTHING_ANATOMY.get(new_id, {}).get('name', str(new_id))
                    
                    label = f"{orig_name}"
                    if new_id != cls_id_1:
                        label += f" -> {new_name}"
                    
                    cv2.putText(vis, label, (int(box[0]), int(box[1])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.putText(vis, note, (int(box[0]), int(box[1])-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            else:
                 cv2.putText(vis, "No Skeleton Found", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            cv2.imshow("Logic Test", vis)
            print(f"Showing {os.path.basename(img_path)}... Press SPACE for next, ESC to exit.")
            
            key = cv2.waitKey(0)
            if key == 27: # ESC
                break 

        cv2.destroyAllWindows()

if __name__ == "__main__":
    tester = LogicTester()
    tester.run_test()