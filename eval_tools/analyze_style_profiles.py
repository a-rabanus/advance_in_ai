import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from math import pi, ceil

# --- CONFIGURATION ---
MODEL_PATH = "output/web_style_classifier.pkl"
SCALER_PATH = "output/web_style_scaler.pkl"
OUTPUT_DIR = "output/"

# Feature Names (Must match order in generate_store_profiles.py)
FEATURES = [
    "Formal", "Casual", "Skin Exp", 
    "Hue(Sin)", "Hue(Cos)", "Sat", "Val",
    "Variety", "Contrast", "Top Layer", 
    "Bot Len", "Complex", "Sleeve Len"
]

def load_data():
    print(f"Loading model from {MODEL_PATH}...")
    with open(MODEL_PATH, 'rb') as f:
        clf = pickle.load(f)
    
    # Extract training data
    # Note: Scikit-learn naming conventions for internal attributes can vary.
    # Usually _fit_X and _y are present for KNN.
    if hasattr(clf, "_fit_X"):
        X = clf._fit_X
        y = clf._y
    else:
        print("Error: Could not retrieve training data from model. Please ensure generate_store_profiles.py was run correctly.")
        exit()
        
    # --- FIX: DECODE LABELS IF STORED AS INTEGERS ---
    # If y contains numbers (0, 1, 2), map them back to strings ("Zara", "HM")
    if np.issubdtype(y.dtype, np.number):
        print("Labels found as integers, decoding to Store Names...")
        y = clf.classes_[y.astype(int)]
    
    print(f"Extracted {len(X)} profiles from {len(np.unique(y))} stores.")
    print(f"Stores found: {np.unique(y)}")
    return X, y

def plot_tsne(X, y):
    print("Generating t-SNE Cluster Map...")
    # Reduce 13 Dimensions -> 2 Dimensions
    # Perplexity must be less than number of samples
    perp = min(30, len(X)-1)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, init='random', learning_rate='auto')
    X_embedded = tsne.fit_transform(X)
    
    df = pd.DataFrame(X_embedded, columns=['x', 'y'])
    df['Store'] = y
    
    plt.figure(figsize=(14, 12))
    sns.scatterplot(
        data=df, x='x', y='y', hue='Store', style='Store', 
        palette="tab20", s=150, alpha=0.9
    )
    
    plt.title("Store Style Clusters (t-SNE Projection)", fontsize=18)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0, title="Brand Identity")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}analysis_tsne_clusters.png")
    print(f"Saved {OUTPUT_DIR}analysis_tsne_clusters.png")

def plot_radar(X, y):
    print("Generating Brand DNA Radar Charts...")
    df = pd.DataFrame(X, columns=FEATURES)
    df['Store'] = y
    
    # Calculate Centroids
    centroids = df.groupby('Store').mean()
    
    # Normalize to 0-1 for plotting consistency
    # (Subtract min, divide by range)
    centroids_norm = (centroids - centroids.min()) / (centroids.max() - centroids.min())
    # Fill NaNs if max == min (e.g. constant feature)
    centroids_norm = centroids_norm.fillna(0.5)

    categories = list(centroids_norm.columns)
    N = len(categories)
    
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1] 
    
    stores = centroids_norm.index.tolist()
    num_stores = len(stores)
    
    # --- GRID CONFIGURATION (4 Columns) ---
    cols = 4
    rows = ceil(num_stores / cols)
    
    # Make figure tall enough to hold rows
    plt.figure(figsize=(20, 5 * rows))
    
    for i, store in enumerate(stores):
        ax = plt.subplot(rows, cols, i+1, polar=True)
        
        values = centroids_norm.loc[store].tolist()
        values += values[:1] 
        
        # Draw the outline
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=store, color='tab:blue')
        # Fill the area
        ax.fill(angles, values, 'tab:blue', alpha=0.25)
        
        # Labels
        plt.xticks(angles[:-1], categories, size=8)
        ax.set_rlabel_position(0)
        plt.yticks([0.25, 0.5, 0.75], [], color="grey", size=7) # Hide radial numbers for cleaner look
        plt.ylim(0, 1)
        
        plt.title(store, size=14, weight='bold', y=1.1)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}analysis_radar_charts.png")
    print(f"Saved {OUTPUT_DIR}analysis_radar_charts.png")

def plot_heatmap(X, y):
    print("Generating Feature Heatmap...")
    df = pd.DataFrame(X, columns=FEATURES)
    df['Store'] = y
    
    centroids = df.groupby('Store').mean()
    
    plt.figure(figsize=(14, 10))
    sns.heatmap(centroids, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5)
    plt.title("Feature Intensity by Store (Z-Scores)", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}analysis_feature_heatmap.png")
    print(f"Saved {OUTPUT_DIR}analysis_feature_heatmap.png")

if __name__ == "__main__":
    X, y = load_data()
    plot_tsne(X, y)
    plot_heatmap(X, y)
    plot_radar(X, y)