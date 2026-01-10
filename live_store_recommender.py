import cv2
import numpy as np
import time
import pickle
import collections
import zmq
from sklearn.neighbors import KNeighborsClassifier
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.layers import batched_nms
from detectron2.structures import pairwise_iou, Boxes
import torch

# --- CONFIGURATION ---
CAMERA_INDEX = 0
FASHION_MODEL = "output/model_final.pth"
STYLE_MODEL = "output/web_style_classifier.pkl"
STYLE_SCALER = "output/web_style_scaler.pkl"
CONFIDENCE = 0.5
IOU_THRESHOLD = 0.5 
ZMQ_PORT = "5555"
WINDOW_NAME = "Smart Style Mirror"
SMOOTHING_WINDOW = 10 

# --- FILTERING LOGIC ---
# Only detections with these statuses will affect the recommendation
FILTER_OUTCOMES = [
    "Confirmed",            # Logic matches anatomy
    "No Rules",             # Items like Vest/Skirt with no strict rules
    # "Geometry Mismatch",  # Exclude bad detections
    # "No Skeleton",        # Exclude if pose model failed
    # "Switched"            # Exclude corrections if desired (Uncomment to include)
]

# --- ANATOMY DEFINITIONS ---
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

# Feature Weights
FORMAL_WEIGHTS = {2: 0.5, 4: 1.0, 8: 0.8, 11: 1.0, 3: 0.5} 
CASUAL_WEIGHTS = {1: 0.5, 6: 1.0, 7: 1.0, 13: 1.0, 5: 0.5, 12: 0.5}
SKIN_EXPOSURE_WEIGHTS = {6: 1.0, 7: 0.8, 13: 1.0, 10: 0.5, 1: 0.3}

# --- MANAGER CLASSES ---

class RecommendationManager:
    """ Handles the Voting and Locking Logic """
    def __init__(self, vote_window=5, lock_duration=5.0):
        self.vote_history = collections.deque(maxlen=vote_window)
        self.current_display = "IDLE"
        self.lock_expiry = 0.0 
        self.lock_duration = lock_duration

    def update(self, detected_store):
        now = time.time()
        
        # Add to history (Treat None as IDLE)
        if detected_store: self.vote_history.append(detected_store)
        else: self.vote_history.append("IDLE")

        # If locked, return current display
        if now < self.lock_expiry:
            return self.current_display

        # Majority Vote
        if len(self.vote_history) > 0:
            vote_counts = collections.Counter(self.vote_history)
            top_choice, count = vote_counts.most_common(1)[0]
            
            # Need 3 out of 5 frames to agree to switch
            if count >= 3:
                if top_choice != self.current_display:
                    self.current_display = top_choice
                    self.lock_expiry = now + self.lock_duration
                    return top_choice

        return self.current_display

class Stabilizer:
    def __init__(self, window=5):
        self.window = window
        self.tracks = {} 
        self.next_id = 0
    
    def update(self, new_boxes, new_classes):
        active_ids = []
        if len(self.tracks) > 0 and len(new_boxes) > 0:
            track_ids = list(self.tracks.keys())
            track_boxes = [self.tracks[tid]['box'] for tid in track_ids]
            iou_matrix = pairwise_iou(Boxes(torch.tensor(track_boxes)), Boxes(torch.tensor(new_boxes)))
            
            matched_indices = set()
            for i, tid in enumerate(track_ids):
                values, indices = iou_matrix[i].topk(1)
                best_iou = values[0].item()
                best_idx = indices[0].item()
                if best_iou > 0.3 and best_idx not in matched_indices:
                    self.tracks[tid]['missed'] = 0
                    self.tracks[tid]['box'] = new_boxes[best_idx]
                    self.tracks[tid]['history'].append(new_classes[best_idx])
                    matched_indices.add(best_idx)
                    active_ids.append(tid)
            
            for i in range(len(new_boxes)):
                if i not in matched_indices:
                    self._create_track(new_boxes[i], new_classes[i])
                    active_ids.append(self.next_id - 1)
        elif len(new_boxes) > 0:
            for i in range(len(new_boxes)):
                self._create_track(new_boxes[i], new_classes[i])
                active_ids.append(self.next_id - 1)
                
        for tid in list(self.tracks.keys()):
            if tid not in active_ids:
                self.tracks[tid]['missed'] += 1
                if self.tracks[tid]['missed'] > 10: del self.tracks[tid]
        return self.tracks

    def _create_track(self, box, cls):
        self.tracks[self.next_id] = {'box': box, 'history': collections.deque([cls], maxlen=self.window), 'missed': 0}
        self.next_id += 1
    
    def get_smoothed_class(self, tid):
        hist = self.tracks[tid]['history']
        return collections.Counter(hist).most_common(1)[0][0] if hist else None

class RecommenderEngine:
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
        
        # Load Style Brain
        with open(STYLE_MODEL, 'rb') as f: self.clf = pickle.load(f)
        with open(STYLE_SCALER, 'rb') as f: self.scaler = pickle.load(f)
        
        self.stabilizer = Stabilizer(window=SMOOTHING_WINDOW)
        self.rec_manager = RecommendationManager(vote_window=5, lock_duration=5.0)
        
        # ZMQ Publisher
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.bind(f"tcp://*:{ZMQ_PORT}")
        print("Brain Connected via ZMQ.")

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

    def extract_vector(self, image, classes, masks):
        # EXACT MATCH of training logic
        formal_score, casual_score, skin_exp = 0.0, 0.0, 0.0
        total_pixels = 0
        avg_h_sin, avg_h_cos, avg_s, avg_v = 0.0, 0.0, 0.0, 0.0
        
        item_count = len(classes)
        has_top_layer, has_bottom_long, has_long_sleeve = 0, 0, 0
        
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
        
        # Return 13-D Vector
        vector = [
            formal_score, casual_score, skin_exp,
            avg_h_sin, avg_h_cos, avg_s, avg_v,
            0.5, 0.5, # Variety & Contrast placeholders
            float(has_top_layer), float(has_bottom_long), float(item_count), float(has_long_sleeve)
        ]
        return np.array(vector)

    def get_prediction(self, vector):
        vec_scaled = self.scaler.transform([vector])
        distances, indices = self.clf.kneighbors(vec_scaled, n_neighbors=5)
        labels = self.clf.classes_[self.clf._y[indices[0]].astype(int)]
        # Return Top 1 Store
        return collections.Counter(labels).most_common(1)[0][0]

def main():
    engine = RecommenderEngine()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        clean_frame = frame.copy()
        
        # 1. Inference
        out_f = engine.pred_fashion(frame)["instances"]
        out_p = engine.pred_pose(frame)["instances"]
        
        keep = batched_nms(out_f.pred_boxes.tensor, out_f.scores, out_f.pred_classes, IOU_THRESHOLD)
        out_f = out_f[keep].to("cpu")
        out_p = out_p.to("cpu")
        
        # 2. Get Skeleton (Largest Person)
        pose_kps = None
        if len(out_p) > 0:
            idx = np.argmax(out_p.pred_boxes.area().numpy())
            pose_kps = out_p.pred_keypoints[idx].numpy()

        # 3. Logic Refinement (Pre-Stabilization)
        curr_boxes, curr_classes, curr_masks = [], [], []
        if len(out_f) > 0:
            boxes = out_f.pred_boxes.tensor.numpy()
            classes = out_f.pred_classes.numpy()
            masks = out_f.pred_masks.numpy()
            
            for i in range(len(boxes)):
                cls_id = classes[i] + 1
                mask = masks[i]
                
                # Fix ID for tracking purposes
                if pose_kps is not None:
                    cls_id, _, _ = engine.refine_class(cls_id, mask, pose_kps)
                
                curr_boxes.append(boxes[i])
                curr_classes.append(cls_id)
                curr_masks.append(mask)

        # 4. Stabilization
        tracks = engine.stabilizer.update(curr_boxes, curr_classes)
        
        # 5. Final Filtering & Data Extraction
        final_classes = []
        final_masks = []
        
        for tid, data in tracks.items():
            if data['missed'] > 0: continue
            
            smoothed_cls = engine.stabilizer.get_smoothed_class(tid)
            box = data['box']
            
            # Match current frame mask to smoothed track
            if len(curr_boxes) > 0:
                dists = np.sum(np.abs(curr_boxes - box), axis=1)
                idx = np.argmin(dists)
                
                if dists[idx] < 20: 
                    matched_mask = curr_masks[idx]
                    
                    # --- CRITICAL FILTERING STEP ---
                    status = "No Skeleton"
                    final_cls_id = smoothed_cls
                    
                    if pose_kps is not None:
                        # Validate the Smoothed Class against Current Frame Anatomy
                        final_cls_id, status, note = engine.refine_class(smoothed_cls, matched_mask, pose_kps)
                    
                    # IGNORE ITEMS THAT FAIL THE CHECK
                    if status in FILTER_OUTCOMES:
                        final_classes.append(final_cls_id)
                        final_masks.append(matched_mask)
                        
                        # UI Feedback
                        x1, y1, x2, y2 = map(int, box)
                        name = CLOTHING_ANATOMY.get(final_cls_id, {}).get('name', str(final_cls_id))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, name, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 6. Recommendation Logic
        current_prediction = None
        
        if len(final_classes) > 0 and pose_kps is not None:
            # Only run brain if valid outfit exists
            vector = engine.extract_vector(clean_frame, final_classes, final_masks)
            current_prediction = engine.get_prediction(vector)
            cv2.putText(frame, f"Detected: {current_prediction}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Waiting for subject...", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 7. Update Manager & Broadcast
        final_decision = engine.rec_manager.update(current_prediction)
        
        engine.socket.send_json({"brand": final_decision})
        
        cv2.putText(frame, f"Billboard Display: {final_decision}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()