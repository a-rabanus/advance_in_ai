import os
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data.datasets import register_coco_instances

# 1. Register your dataset
register_coco_instances(
    "fashion_train", 
    {}, 
    "datasets/deepfashion2/train_coco.json", 
    "datasets/deepfashion2/train/image"
)

# 2. Configuration
cfg = get_cfg()

# Load architecture
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))

# --- RESUME SETUP ---
# Point directly to your local file. Do NOT use model_zoo.get_checkpoint_url() for local files.
cfg.MODEL.WEIGHTS = "output/model_final.pth" 

# --- 8GB GPU OPTIMIZATIONS ---
cfg.SOLVER.IMS_PER_BATCH = 4          # Try 4. If you get "Out of Memory", change this back to 2.
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 64
cfg.DATALOADER.NUM_WORKERS = 4

# Training Hyperparameters
cfg.DATASETS.TRAIN = ("fashion_train",)
cfg.DATASETS.TEST = ()                
cfg.SOLVER.BASE_LR = 0.00025          

# Long Training Schedule (Targeting ~15 Epochs)
cfg.SOLVER.MAX_ITER = 200000            
cfg.SOLVER.STEPS = [120000, 160000]   # Decay LR at 60% and 80% of training
cfg.SOLVER.CHECKPOINT_PERIOD = 5000   # Save every ~1 hour

cfg.TEST.EVAL_PERIOD = 0 

# Dataset Specifics
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 14

cfg.OUTPUT_DIR = "./output"
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

# 3. Execution Block
if __name__ == "__main__":
    trainer = DefaultTrainer(cfg)
    # CRITICAL: Set resume=True to load the "output/model_final.pth" defined above
    # and continue exactly where you left off (iteration 3000).
    trainer.resume_or_load(resume=True)
    trainer.train()