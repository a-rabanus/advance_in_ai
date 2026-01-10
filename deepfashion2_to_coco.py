import json
import os
import glob
from PIL import Image
from tqdm import tqdm

# --- CONFIGURATION ---
# Adjust these paths if your folders are named differently
# IMAGE_DIR = "datasets/deepfashion2/train/image"
# ANNO_DIR = "datasets/deepfashion2/train/annos"
# OUTPUT_JSON = "datasets/deepfashion2/train_coco.json"

IMAGE_DIR = "datasets/deepfashion2/validation/image"
ANNO_DIR = "datasets/deepfashion2/validation/annos"
OUTPUT_JSON = "datasets/deepfashion2/val_coco.json"
# ---------------------

dataset = {
    "info": {}, "licenses": [], "images": [], "annotations": [], "categories": []
}

# Define the 13 DeepFashion2 Categories
categories = [
    "short_sleeved_shirt", "long_sleeved_shirt", "short_sleeved_outwear", "long_sleeved_outwear",
    "vest", "sling", "shorts", "trousers", "skirt", "short_sleeved_dress",
    "long_sleeved_dress", "vest_dress", "sling_dress"
]

for i, name in enumerate(categories, 1):
    dataset['categories'].append({'id': i, 'name': name, 'supercategory': 'clothes'})

# Find all annotation files
anno_files = glob.glob(os.path.join(ANNO_DIR, "*.json"))
print(f"Found {len(anno_files)} annotation files. Processing...")

sub_index = 0 
for json_file in tqdm(anno_files):
    # Get image ID from filename (e.g., '000001.json' -> 1)
    file_id_str = os.path.splitext(os.path.basename(json_file))[0]
    try:
        image_id = int(file_id_str)
    except ValueError:
        continue 
    
    image_name = f"{file_id_str}.jpg"
    image_path = os.path.join(IMAGE_DIR, image_name)

    if not os.path.exists(image_path):
        continue

    # Get Image Size
    with Image.open(image_path) as img:
        width, height = img.size

    dataset['images'].append({
        'file_name': image_name, 'id': image_id, 'width': width, 'height': height
    })

    # Process Annotations
    with open(json_file, 'r') as f:
        data = json.load(f)
        
        for key, value in data.items():
            if key in ['source', 'pair_id']:
                continue
            
            sub_index += 1
            box = value['bounding_box']
            # Convert [x1, y1, x2, y2] to COCO [x, y, w, h]
            w = box[2] - box[0]
            h = box[3] - box[1]
            
            dataset['annotations'].append({
                'id': sub_index,
                'image_id': image_id,
                'category_id': value['category_id'],
                'bbox': [box[0], box[1], w, h],
                'area': w * h,
                'segmentation': value['segmentation'],
                'iscrowd': 0
            })

print(f"Saving to {OUTPUT_JSON}...")
with open(OUTPUT_JSON, 'w') as f:
    json.dump(dataset, f)
print("Conversion Complete.")