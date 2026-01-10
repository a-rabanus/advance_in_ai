import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# --- FILTERING OPTIONS ---
# Comment out the lines you want to EXCLUDE from the matrix.
# If a row's 'logic_outcome' matches one of these strings (or starts with "Switched"), it is kept.
FILTER_OUTCOMES = [
    "Confirmed",            # Logic agreed with the model
    "No Rules",             # Class has no anatomy rules (e.g. Vest)
    # "Geometry Mismatch",    # Logic failed but kept original (e.g. Forbidden joint found)
    "No Skeleton",          # Pose model failed to find person
    # "Switched",             # KEEP THIS to see all successful logic fixes
]

# --- CONFIGURATION ---
CSV_INPUT = "output/evaluation_results.csv"

# Lambda to create filename
get_filename = lambda filters: f"output/fusion_confusion_matrix_filtered_{'_'.join(filters)}.png"
OUTPUT_PLOT = get_filename(FILTER_OUTCOMES)

# Full 13 Class Names (1-based index)
CLASS_NAMES = [
    "Short Sleeve Top",    # 1
    "Long Sleeve Top",     # 2
    "Short Outwear",       # 3
    "Long Outwear",        # 4
    "Vest",                # 5
    "Sling",               # 6
    "Shorts",              # 7
    "Trousers",            # 8
    "Skirt",               # 9
    "Short Dress",         # 10
    "Long Dress",          # 11
    "Vest Dress",          # 12
    "Sling Dress"          # 13
]

def plot_matrix():
    print(f"Reading {CSV_INPUT}...")
    if not pd.io.common.file_exists(CSV_INPUT):
        print(f"Error: {CSV_INPUT} not found. Run generate_eval_data.py first.")
        return

    df = pd.read_csv(CSV_INPUT)
    initial_count = len(df)

    # --- FILTERING LOGIC ---
    # We create a mask to keep rows based on the FILTER_OUTCOMES list
    keep_mask = pd.Series([False] * len(df))

    for option in FILTER_OUTCOMES:
        if option == "Switched":
            # Special case: Matches "Switched to Long Dress", "Switched to Trousers", etc.
            keep_mask |= df["logic_outcome"].str.startswith("Switched")
        else:
            # Exact match for others
            keep_mask |= (df["logic_outcome"] == option)

    df_filtered = df[keep_mask]
    
    print(f"Filtering complete: {len(df_filtered)} / {initial_count} samples kept.")
    print("Breakdown of outcomes in this plot:")
    print(df_filtered["logic_outcome"].value_counts())

    if len(df_filtered) == 0:
        print("Error: No data left after filtering! Check your FILTER_OUTCOMES list.")
        return

    # --- PLOTTING ---
    y_true = df_filtered["ground_truth"]
    y_pred = df_filtered["fusion_pred"]
    
    # 1-13 labels
    labels = list(range(1, 14)) 
    
    # Create Matrix (Row-normalized)
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize='true')
    
    plt.figure(figsize=(14, 11))
    
    # Clean up 0.00 cells
    mask = (cm == 0)
    
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', mask=mask,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                vmin=0.0, vmax=1.0) 
    
    plt.xlabel('Predicted (Fusion Logic)')
    plt.ylabel('Actual (Ground Truth)')
    plt.title(f'Normalized Confusion Matrix\n(Filtered N={len(df_filtered)})')
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    
    plt.savefig(OUTPUT_PLOT)
    print(f"Matrix saved to {OUTPUT_PLOT}")

    # Calculate Global Accuracy for this slice
    acc = (y_true == y_pred).mean()
    print(f"Accuracy on filtered data: {acc*100:.2f}%")

if __name__ == "__main__":
    plot_matrix()