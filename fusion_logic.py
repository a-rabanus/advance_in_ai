import cv2
import numpy as np
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo

# --- CONFIGURATION ---
FASHION_MODEL_PATH = "output/model_final.pth"
CONFIDENCE_THRESH = 0.5
# ---------------------

class FusionEngine:
    def __init__(self):
        # 1. Load Your Fashion Model (The "What")
        print("Loading Fashion Model...")
        self.cfg_fashion = get_cfg()
        self.cfg_fashion.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_fashion.MODEL.ROI_HEADS.NUM_CLASSES = 14
        self.cfg_fashion.MODEL.WEIGHTS = FASHION_MODEL_PATH
        self.cfg_fashion.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONFIDENCE_THRESH
        self.fashion_predictor = DefaultPredictor(self.cfg_fashion)

        # 2. Load Human Pose Model (The "Structure")
        # We use a pre-trained Keypoint R-CNN from Model Zoo
        print("Loading Pose Model...")
        self.cfg_pose = get_cfg()
        self.cfg_pose.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
        self.cfg_pose.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
        self.cfg_pose.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
        self.pose_predictor = DefaultPredictor(self.cfg_pose)
        
        # COCO Keypoint Indices
        self.KP_NOSE = 0
        self.KP_L_SHOULDER = 5
        self.KP_R_SHOULDER = 6
        self.KP_L_ELBOW = 7
        self.KP_R_ELBOW = 8
        self.KP_L_WRIST = 9
        self.KP_R_WRIST = 10
        self.KP_L_KNEE = 13
        self.KP_R_KNEE = 14
        self.KP_L_ANKLE = 15
        self.KP_R_ANKLE = 16

    def is_point_in_mask(self, point, mask_poly):
        """
        Geometric check: Is a specific (x,y) joint inside the clothing polygon?
        """
        # Convert binary mask to polygon for pointPolygonTest
        # (This assumes mask_poly is a binary mask from Detectron)
        contours, _ = cv2.findContours(mask_poly.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Measure distance from point to polygon edge. 
            # Positive = Inside, Negative = Outside.
            dist = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), measureDist=False)
            if dist >= 0:
                return True
        return False

    def analyze_image(self, image):
        # Run both models (Parallelizable in threads if needed)
        out_fashion = self.fashion_predictor(image)["instances"].to("cpu")
        out_pose = self.pose_predictor(image)["instances"].to("cpu")

        if len(out_pose) == 0 or len(out_fashion) == 0:
            return "No person or clothing detected."

        # Assume largest person is the target
        pose_idx = np.argmax(out_pose.pred_boxes.area().numpy())
        keypoints = out_pose.pred_keypoints[pose_idx].numpy() # shape (17, 3) -> [x, y, visibility]

        results = []

        # Iterate through detected clothes
        for i in range(len(out_fashion)):
            class_id = out_fashion.pred_classes[i].item()
            mask = out_fashion.pred_masks[i].numpy()
            
            # --- LOGIC CORRECTION ENGINE ---
            
            # CASE A: TOPS (Is it Short or Long Sleeve?)
            # Fashion Classes: 1 (Short Top), 2 (Long Top), 3 (Short Outwear), 4 (Long Outwear)
            if class_id in [1, 2, 3, 4]:
                # Check Wrists (Left or Right)
                # Note: We check if ANY wrist is covered.
                l_wrist_in = self.is_point_in_mask(keypoints[self.KP_L_WRIST], mask)
                r_wrist_in = self.is_point_in_mask(keypoints[self.KP_R_WRIST], mask)
                
                if l_wrist_in or r_wrist_in:
                    correction = "Long Sleeve"
                    # If model thought it was short (1 or 3), we detected a mismatch!
                    if class_id in [1, 3]:
                        print(f"Correction: Model saw Class {class_id} (Short), but Wrist is covered -> Promoting to Long.")
                else:
                    correction = "Short Sleeve"
            
            # CASE B: BOTTOMS (Shorts or Trousers?)
            # Fashion Classes: 7 (Shorts), 8 (Trousers)
            elif class_id in [7, 8]:
                # Check Ankles
                l_ankle_in = self.is_point_in_mask(keypoints[self.KP_L_ANKLE], mask)
                r_ankle_in = self.is_point_in_mask(keypoints[self.KP_R_ANKLE], mask)
                
                if l_ankle_in or r_ankle_in:
                    correction = "Trousers"
                    if class_id == 7:
                         print(f"Correction: Model saw Shorts, but Ankle is covered -> Promoting to Trousers.")
                else:
                    correction = "Shorts"

            # Visualization (Draw Skeleton on top)
            for kp in keypoints:
                x, y, vis = kp
                if vis > 0.05:
                    cv2.circle(image, (int(x), int(y)), 5, (0, 255, 255), -1)

        return image

# --- RUN IT ---
if __name__ == "__main__":
    engine = FusionEngine()
    im = cv2.imread("datasets/deepfashion2/validation/image/000005.jpg")
    result = engine.analyze_image(im)
    cv2.imshow("Skeleton Logic", result)
    cv2.waitKey(0)