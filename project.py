"""
Discrete Mathematics (Graph Theory) Image-as-Graph Project
Implements:
Phase I: Region Adjacency Graph (RAG) using SLIC (~200 regions) + Degree Centrality + Bridges
Phase II: Color Similarity Network (8–12 dominant colors via KMeans) + MST (Color Backbone) + Modularity
Phase III: Visual Flow on RAG + Closeness Centrality + Average Path Length

Outputs:
- figures/superpixels.png
- figures/mst_color_backbone.png
- figures/bridges_overlay.png
- results.txt  (copy into report)
"""

import os
import sys
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from skimage import io, segmentation, color, transform
from skimage.graph import rag_mean_color
from scipy import ndimage 

from sklearn.cluster import KMeans
from networkx.algorithms.community import greedy_modularity_communities, modularity


# -----------------------------
# User settings (EDIT IF NEEDED)
# -----------------------------
IMG_PATH = "desert_dunes.jpg"  # <-- change if your filename is different
MAX_SIZE = 1000               # professor constraint: <= 1000x1000
N_SUPERPIXELS = 250           # Phase I requirement
SLIC_COMPACTNESS = 30         # recommended starting point
K_COLORS = 11                 # Phase II requirement: 8–12 (default 10)
RANDOM_STATE = 42             # reproducibility
FIG_DIR = "figures"


# -----------------------------
# Helpers
# -----------------------------
def ensure_fig_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def load_and_resize_image(path: str, max_size: int = 1000) -> np.ndarray:
    """Load image and resize if larger than max_size in any dimension."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Image file not found: {path}\n"
            f"Make sure {path} is inside your GraphProject folder."
        )

    img = io.imread(path)

    # Ensure RGB (some images load as RGBA)
    if img.ndim == 2:
        # grayscale -> rgb
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 4:
        img = img[:, :, :3]

    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        new_h = int(round(h * scale))
        new_w = int(round(w * scale))
        img = transform.resize(img, (new_h, new_w), anti_aliasing=True, preserve_range=True).astype(np.uint8)

    return img


def build_rag_graph(image: np.ndarray, n_segments: int, compactness: float):
    """Phase I: SLIC + RAG. Returns labels and NetworkX graph."""
    labels = segmentation.slic(
        image,
        n_segments=n_segments,
        compactness=compactness,
        start_label=1
    )

    rag = rag_mean_color(image, labels, mode="distance")

    G = nx.Graph()
    for n1, n2, data in rag.edges(data=True):
        # weight = color distance between adjacent regions
        w = float(data.get("weight", 1.0))
        G.add_edge(int(n1), int(n2), weight=w)

    return labels, G


def plot_superpixels(labels: np.ndarray, filename="superpixels.png"):
    """Save superpixel visualization (no white margins)."""
    out = os.path.join(FIG_DIR, filename)

    fig = plt.figure(frameon=False)
    # keep same aspect ratio as labels
    fig.set_size_inches(labels.shape[1] / 100, labels.shape[0] / 100)

    plt.imshow(labels)
    plt.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    plt.savefig(out, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close()
    return out


def plot_bridges_overlay(image: np.ndarray, labels: np.ndarray, bridges_edges):
    """
    Correctly highlight only the bridge edges themselves.
    """
    # Create a mask for pixels that lie on boundaries between specific region pairs
    bridge_mask = np.zeros(labels.shape, dtype=bool)
    
    # For each bridge edge, find the boundary pixels between those two regions
    for u, v in bridges_edges:
        # Create a binary mask for each region
        mask_u = (labels == u)
        mask_v = (labels == v)
        
        # Dilate each mask slightly and find intersection
        dilated_u = ndimage.binary_dilation(mask_u)
        dilated_v = ndimage.binary_dilation(mask_v)
        
        # Boundary pixels are where dilated masks intersect but original masks don't
        boundary = (dilated_u & dilated_v) & ~(mask_u & mask_v)
        bridge_mask |= boundary
    
    # Create overlay
    overlay = image.copy()
    
    # Highlight bridge boundaries in bright red
    overlay[bridge_mask] = [255, 0, 0]
    
    # Optional: dim normal boundaries slightly for contrast
    all_boundaries = segmentation.find_boundaries(labels, mode="thick")
    overlay[all_boundaries & ~bridge_mask] = (overlay[all_boundaries & ~bridge_mask] * 0.7).astype(np.uint8)
    
    # Save with proper formatting
    fig = plt.figure(frameon=False)
    fig.set_size_inches(image.shape[1] / 100, image.shape[0] / 100)
    plt.imshow(overlay)
    plt.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    out = os.path.join(FIG_DIR, "bridges_overlay.png")
    plt.savefig(out, dpi=100, bbox_inches='tight', pad_inches=0)
    plt.close()
    return out

def extract_dominant_colors(image: np.ndarray, k: int, random_state: int = 42):
    """Phase II: K-means dominant colors in Lab space (more perceptual)."""
    # Convert RGB -> Lab for more meaningful color distances
    img_float = image.astype(np.float32) / 255.0
    lab = color.rgb2lab(img_float)
    pixels = lab.reshape(-1, 3)

    # Sample pixels for speed (optional but safe)
    n = pixels.shape[0]
    sample_size = min(60000, n)
    idx = np.random.default_rng(random_state).choice(n, size=sample_size, replace=False)
    sample = pixels[idx]

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    kmeans.fit(sample)

    centers_lab = kmeans.cluster_centers_

    # Convert centers back to RGB for plotting palette
    centers_rgb = (color.lab2rgb(centers_lab[np.newaxis, :, :]).squeeze() * 255.0)
    centers_rgb = np.clip(centers_rgb, 0, 255).astype(np.uint8)

    return centers_lab, centers_rgb


def build_color_graph(centers_lab: np.ndarray):
    """Build fully-connected weighted graph where weights = Euclidean distance in Lab space."""
    k = centers_lab.shape[0]
    G = nx.Graph()
    for i in range(k):
        for j in range(i + 1, k):
            dist = float(np.linalg.norm(centers_lab[i] - centers_lab[j]))
            G.add_edge(i, j, weight=dist)
    return G

def sparsify_color_graph_knn(G_full: nx.Graph, k: int = 3) -> nx.Graph:
    """
    Build a k-NN sparsified graph from a fully-connected weighted color graph.
    Keeps the k smallest-distance edges from each node (undirected union).
    """
    G_sparse = nx.Graph()
    G_sparse.add_nodes_from(G_full.nodes())

    for u in G_full.nodes():
        # sort neighbors by weight (distance)
        nbrs = sorted(G_full[u].items(), key=lambda item: item[1]["weight"])
        for v, data in nbrs[:k]:
            G_sparse.add_edge(u, v, weight=float(data["weight"]))

    return G_sparse

def plot_color_mst(centers_rgb: np.ndarray, mst: nx.Graph):
    """
    Plot MST with nodes colored by the dominant colors.
    """
    plt.figure()
    pos = nx.spring_layout(mst, seed=RANDOM_STATE)

    # Node colors
    node_colors = [centers_rgb[i] / 255.0 for i in mst.nodes()]
    nx.draw_networkx_nodes(mst, pos, node_color=node_colors, node_size=700, edgecolors="black")
    nx.draw_networkx_labels(mst, pos, font_color="white")
    nx.draw_networkx_edges(mst, pos, width=2)

    # Edge labels = weight (rounded)
    edge_labels = {(u, v): f"{d['weight']:.1f}" for u, v, d in mst.edges(data=True)}
    nx.draw_networkx_edge_labels(mst, pos, edge_labels=edge_labels, font_size=8)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out = os.path.join(FIG_DIR, "mst_color_backbone.png")
    plt.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()
    return out

def save_clean_image(img, out_path):
    fig = plt.figure(frameon=False)
    fig.set_size_inches(img.shape[1] / 100, img.shape[0] / 100)

    plt.imshow(img)
    plt.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(out_path, dpi=100, bbox_inches='tight', pad_inches=0)
    plt.close()

def graph_entropy_degree(G: nx.Graph) -> float:
    """Optional metric: degree-distribution entropy."""
    degrees = np.array([d for _, d in G.degree()], dtype=float)
    if degrees.size == 0:
        return 0.0
    p = degrees / degrees.sum() if degrees.sum() > 0 else np.ones_like(degrees) / len(degrees)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())

def compute_svi(num_bridges: int, num_edges: int) -> float:
    """Structural Vulnerability Index: SVI = B / E"""
    return float(num_bridges) / float(num_edges) if num_edges > 0 else 0.0


def small_world_Lrand(N: int, avg_degree: float) -> float:
    """
    Random-graph approximation:
    L_rand ≈ log(N) / log(<k>)
    """
    if N <= 1 or avg_degree <= 1:
        return float("nan")
    return float(np.log(N) / np.log(avg_degree))


def brighten_image(image: np.ndarray, factor: float = 1.2) -> np.ndarray:
    """
    Brighten image by multiplying pixel values (clipped to 0..255).
    factor=1.2 means +20%.
    """
    img = image.astype(np.float32) * factor
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def analyze_image_version(image: np.ndarray, version_name: str):
    """
    Runs Phase I + III + II metrics for a given image version.
    Returns a dict of results + key objects for plots if needed.
    """
    labels, G_spatial = build_rag_graph(image, N_SUPERPIXELS, SLIC_COMPACTNESS)

    degree_c = nx.degree_centrality(G_spatial)
    bridges = list(nx.bridges(G_spatial))
    B = len(bridges)
    E = G_spatial.number_of_edges()
    N = G_spatial.number_of_nodes()
    avg_degree = (2 * E / N) if N > 0 else 0.0

    svi = compute_svi(B, E)

    # Path metrics (use largest connected component if needed)
    if nx.is_connected(G_spatial):
        avg_path_len = nx.average_shortest_path_length(G_spatial)
        closeness = nx.closeness_centrality(G_spatial)
        G_for_paths = G_spatial
    else:
        largest_cc_nodes = max(nx.connected_components(G_spatial), key=len)
        G_for_paths = G_spatial.subgraph(largest_cc_nodes).copy()
        avg_path_len = nx.average_shortest_path_length(G_for_paths)
        closeness = nx.closeness_centrality(G_for_paths)

    center_node = max(closeness, key=closeness.get)

    # Small-world comparison
    Lrand = small_world_Lrand(N, avg_degree)
    small_world_ratio = (avg_path_len / Lrand) if (Lrand == Lrand and Lrand > 0) else float("nan")  # Lrand==Lrand checks not-NaN

    # Color network metrics
    centers_lab, centers_rgb = extract_dominant_colors(image, K_COLORS, RANDOM_STATE)

    # Full complete color graph (required by project)
    G_color = build_color_graph(centers_lab)

    # MST computed from full graph (correct)
    mst = nx.minimum_spanning_tree(G_color, weight="weight")

    #sparsified graph for meaningful modularity 
    G_color_sparse = sparsify_color_graph_knn(G_color, k=3)

    communities = list(greedy_modularity_communities(G_color_sparse, weight="weight"))
    mod_score = modularity(G_color_sparse, communities, weight="weight")


    results = {
        "version": version_name,
        "img_h": image.shape[0],
        "img_w": image.shape[1],
        "superpixels": N_SUPERPIXELS,
        "rag_nodes": N,
        "rag_edges": E,
        "bridges": B,
        "svi": svi,
        "avg_degree": avg_degree,
        "avg_path_len": float(avg_path_len),
        "Lrand": float(Lrand) if Lrand == Lrand else float("nan"),
        "L_over_Lrand": float(small_world_ratio) if small_world_ratio == small_world_ratio else float("nan"),
        "center_node": int(center_node),
        "max_closeness": float(closeness[center_node]),
        "k_colors": K_COLORS,
        "mst_edges": mst.number_of_edges(),
        "mst_total_weight": float(sum(d['weight'] for u,v,d in mst.edges(data=True))),
        "color_sparse_edges": G_color_sparse.number_of_edges(),
        "modularity": float(mod_score),
        "num_color_communities": len(communities),
        "degree_entropy_rag": graph_entropy_degree(G_spatial),
        "degree_entropy_color": graph_entropy_degree(G_color),
        # objects (optional for plots)
        "labels": labels,
        "G_spatial": G_spatial,
        "bridges_edges": bridges,
        "centers_rgb": centers_rgb,
        "mst": mst,
    }

    # Top-5 degree centrality
    top_deg = sorted(degree_c.items(), key=lambda x: x[1], reverse=True)[:5]
    results["top5_degree"] = [(int(n), float(v)) for n, v in top_deg]

    return results

def compute_ssi_and_cfi(orig_results, perturbed_results, perturbed_name):
    """
    Compute Structural Stability Index (SSI) and Chromatic Flow Index (CFI)
    
    SSI = L_original / L_perturbed  (measures resistance to structural distortion)
    CFI = 1 / total_MST_weight      (measures smoothness of chromatic transitions)
    
    Returns dictionary with all indices
    """
    # Structural Stability Index
    ssi = orig_results['avg_path_len'] / perturbed_results['avg_path_len']
    
    # Chromatic Flow Index (higher = smoother transitions)
    cfi_orig = 1.0 / orig_results['mst_total_weight'] if orig_results['mst_total_weight'] > 0 else float('inf')
    cfi_pert = 1.0 / perturbed_results['mst_total_weight'] if perturbed_results['mst_total_weight'] > 0 else float('inf')
    cfi_ratio = cfi_pert / cfi_orig if cfi_orig > 0 else float('inf')
    
    return {
        'perturbation': perturbed_name,
        'ssi': ssi,
        'cfi_original': cfi_orig,
        'cfi_perturbed': cfi_pert,
        'cfi_ratio': cfi_ratio,
        'interpretation': {
            'ssi': 'Near 1.0 = high structural stability',
            'cfi': 'Higher CFI = smoother color transitions'
        }
    }
def crop_top_portion(image: np.ndarray, fraction: float = 0.3) -> np.ndarray:
    """
    Crop the top 'fraction' of the image height.
    fraction=0.3 removes top 30%.
    """
    h = image.shape[0]
    crop_start = int(h * fraction)
    return image[crop_start:, :, :]

def plot_effective_center(image, labels, center_node, filename="effective_center.png"):
    """Highlight the effective visual center region in RED."""
    overlay = image.copy()
    center_mask = (labels == center_node)
    
    # Make the center region bright red
    overlay[center_mask] = [255, 0, 0]
    
    # Add a subtle glow effect
    from scipy.ndimage import binary_dilation
    glow_mask = binary_dilation(center_mask, iterations=3)
    overlay[glow_mask & ~center_mask] = (overlay[glow_mask & ~center_mask] * 0.7 + 
                                         np.array([255, 100, 100]) * 0.3).astype(np.uint8)
    
    fig = plt.figure(frameon=False)
    fig.set_size_inches(image.shape[1] / 100, image.shape[0] / 100)
    plt.imshow(overlay)
    plt.axis("off")
    plt.title(f"Effective Visual Center (Node {center_node})", fontsize=14)
    plt.subplots_adjust(left=0, right=1, top=0.95, bottom=0)
    
    out = os.path.join(FIG_DIR, filename)
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    return out

# -----------------------------
# Main
# -----------------------------
def main():
    ensure_fig_dir()

    # Load original image
    image = load_and_resize_image(IMG_PATH, MAX_SIZE)

    # --- ORIGINAL ANALYSIS ---
    orig = analyze_image_version(image, "Original")

    # After orig = analyze_image_version(...)
    center_fig = plot_effective_center(image, orig["labels"], orig["center_node"])

    # Figures for original (same as before)
    sp_fig = plot_superpixels(orig["labels"], "superpixels_original.png")
    mst_fig = plot_color_mst(orig["centers_rgb"], orig["mst"])
    bridges_fig = plot_bridges_overlay(image, orig["labels"], orig["bridges_edges"])

    # --- BRIGHTNESS PERTURBATION (+20%) ---
    bright_img = brighten_image(image, factor=1.2)
    bright = analyze_image_version(bright_img, "Brightened(+20%)")

    # --- CROPPING EXPERIMENT (remove sky) ---
    cropped_img = crop_top_portion(image, fraction=0.3)
    cropped = analyze_image_version(cropped_img, "Cropped(remove top 30%)")

    # Creative-extension indices
    # SRR definition you print: SRR = L_perturbed / L_original
    srr_bright = bright["avg_path_len"] / orig["avg_path_len"] if orig["avg_path_len"] > 0 else float("nan")
    srr_crop   = cropped["avg_path_len"] / orig["avg_path_len"] if orig["avg_path_len"] > 0 else float("nan")

    # SSI + CFI package (uses mst_total_weight already stored in results dict)
    ssi_bright = compute_ssi_and_cfi(orig, bright, "Brightness(+20%)")
    ssi_crop   = compute_ssi_and_cfi(orig, cropped, "Cropping(top30%)")

    # Save cropped superpixel visualization
    cropped_sp_fig = plot_superpixels(cropped["labels"], "superpixels_cropped.png")

    # Save results.txt with extra sections A, B, C
    results_path = "results.txt"
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("=== IMAGE-AS-GRAPH PROJECT RESULTS ===\n\n")
        f.write(f"Image file: {IMG_PATH}\n")
        f.write(f"Image size used: {orig['img_h']} x {orig['img_w']}\n\n")

        # -------------------------
        # PHASE I (RAG)
        # -------------------------
        f.write("PHASE I: Region Adjacency Graph (RAG)\n")
        f.write(f"Superpixels (approx regions): {orig['superpixels']}\n")
        f.write(f"RAG nodes: {orig['rag_nodes']}\n")
        f.write(f"RAG edges: {orig['rag_edges']}\n")
        f.write(f"Number of bridges: {orig['bridges']}\n")
        f.write("Top-5 nodes by degree centrality (node: value):\n")
        for n, val in orig["top5_degree"]:
            f.write(f"  {n}: {val:.4f}\n")
        f.write(f"Degree-entropy (optional): {orig['degree_entropy_rag']:.4f}\n\n")

        # -------------------------
        # A) SVI
        # -------------------------
        f.write("A) Structural Vulnerability Index (SVI)\n")
        f.write("SVI = B / E, where B = #bridges and E = #edges in the RAG.\n")
        f.write(f"B = {orig['bridges']}, E = {orig['rag_edges']}, SVI = {orig['svi']:.6f}\n\n")

        # -------------------------
        # PHASE II (Color network)
        # -------------------------
        f.write("PHASE II: Color Similarity Network\n")
        f.write(f"Dominant colors (KMeans): {orig['k_colors']}\n")
        f.write(f"Color graph nodes: {orig['k_colors']}\n")

        full_edges = (orig['k_colors'] * (orig['k_colors'] - 1)) // 2
        f.write(f"Color graph edges (complete): {full_edges}\n")
        f.write(f"Color graph edges (kNN sparse, k=3): {orig['color_sparse_edges']}\n")

        f.write(f"MST edges (should be K-1): {orig['mst_edges']}\n")
        f.write(f"MST total weight: {orig['mst_total_weight']:.4f}\n")

        f.write(f"Modularity (greedy communities on kNN graph): {orig['modularity']:.4f}\n")
        f.write(f"Number of communities found (kNN graph): {orig['num_color_communities']}\n")
        f.write(f"Degree-entropy (optional): {orig['degree_entropy_color']:.4f}\n\n")

        # -------------------------
        # PHASE III (Visual flow)
        # -------------------------
        f.write("PHASE III: Visual Flow / Path Analysis (on RAG)\n")
        f.write(f"Average path length: {orig['avg_path_len']:.4f}\n")
        f.write(f"Effective visual center (max closeness node): {orig['center_node']}\n")
        f.write(f"Max closeness value: {orig['max_closeness']:.6f}\n\n")

        # -------------------------
        # B) Small-world comparison
        # -------------------------
        f.write("B) Small-World Comparison\n")
        f.write("Approx random-graph path length: L_rand ≈ log(N) / log(<k>)\n")
        f.write(f"N = {orig['rag_nodes']}, <k> = {orig['avg_degree']:.4f}\n")
        f.write(f"L = {orig['avg_path_len']:.4f}, L_rand = {orig['Lrand']:.4f}\n")
        f.write(f"L / L_rand = {orig['L_over_Lrand']:.4f}  (>1 indicates structured spatial layering rather than random-like efficiency)\n\n")

        # -------------------------
        # C) Brightness perturbation table
        # -------------------------
        f.write("C) Creative Extension — Brightness Perturbation (+20%)\n")
        f.write("Recomputed key metrics after increasing brightness by 20%.\n\n")
        f.write("Version | Bridges | SVI | Modularity | Communities | Avg Path Length | L/L_rand\n")
        f.write("--------|---------|-----|------------|-------------|-----------------|---------\n")
        f.write(f"{orig['version']} | {orig['bridges']} | {orig['svi']:.6f} | {orig['modularity']:.4f} | {orig['num_color_communities']} | {orig['avg_path_len']:.4f} | {orig['L_over_Lrand']:.4f}\n")
        f.write(f"{bright['version']} | {bright['bridges']} | {bright['svi']:.6f} | {bright['modularity']:.4f} | {bright['num_color_communities']} | {bright['avg_path_len']:.4f} | {bright['L_over_Lrand']:.4f}\n")
        f.write(f"{cropped['version']} | {cropped['bridges']} | {cropped['svi']:.6f} | {cropped['modularity']:.4f} | {cropped['num_color_communities']} | {cropped['avg_path_len']:.4f} | {cropped['L_over_Lrand']:.4f}\n")

        f.write("\n" + "="*60 + "\n")
        f.write("CREATIVE EXTENSION - DETAILED METRICS\n")
        f.write("="*60 + "\n\n")

        f.write("Structural Robustness Ratio (SRR = L_perturbed / L_original):\n")
        f.write(f"  Brightness (+20%): {srr_bright:.4f} ")
        f.write("(>0.9 indicates high structural stability)\n")
        f.write(f"  Cropping (top 30%): {srr_crop:.4f}\n\n")

        f.write("Structural Stability Index (SSI = L_original / L_perturbed):\n")
        f.write(f"  Brightness (+20%): {ssi_bright['ssi']:.4f} ")
        f.write("(Near 1.0 = high resistance to distortion)\n")
        f.write(f"  Cropping (top 30%): {ssi_crop['ssi']:.4f}\n\n")

        f.write("Chromatic Flow Index (CFI = 1 / total_MST_weight):\n")
        f.write(f"  Original CFI: {ssi_bright['cfi_original']:.6f}\n")
        f.write(f"  Brightened CFI: {ssi_bright['cfi_perturbed']:.6f}\n")
        f.write(f"  CFI Ratio (brightened/original): {ssi_bright['cfi_ratio']:.4f}\n")
        f.write(f"  Cropped CFI: {ssi_crop['cfi_perturbed']:.6f}\n")
        f.write(f"  CFI Ratio (cropped/original): {ssi_crop['cfi_ratio']:.4f}\n\n")

        f.write("Interpretation:\n")
        f.write(f"  - SRR close to 1.0: Average path length remains stable, indicating preserved spatial topology despite perturbation\n")
        f.write(f"  - SSI ≈ 1.0: Composition resists structural distortion\n")
        f.write(f"  - Higher CFI: Smoother chromatic transitions (tonal harmony)\n")

        f.write("\nFIGURES SAVED:\n")
        f.write(f"  {sp_fig}\n")
        f.write(f"  {cropped_sp_fig}\n")
        f.write(f"  {mst_fig}\n")
        f.write(f"  {bridges_fig}\n")
        f.write(f"  {center_fig}\n") 

    # Print summary to terminal
    print("✅ Done!")
    print(f"- Saved results: {results_path}")
    print(f"- Saved figures in: {FIG_DIR}/")
    print(f"- Bridges found (original): {orig['bridges']}")
    print(f"- SVI (original): {orig['svi']:.6f}")
    print(f"- Modularity (original): {orig['modularity']:.4f}")
    print(f"- Avg path length (original): {orig['avg_path_len']:.4f}")
    print(f"- L_rand (original): {orig['Lrand']:.4f}")
    print(f"- L/L_rand (original): {orig['L_over_Lrand']:.4f}")
    print(f"- Effective center node (original): {orig['center_node']}")
    print(f"- Brightness test complete: {bright['version']}")
    print(f"\n📊 Creative Extension Metrics:")
    print(f"   SRR (brightness): {srr_bright:.4f}")
    print(f"   SRR (cropping): {srr_crop:.4f}")
    print(f"   SSI (brightness): {ssi_bright['ssi']:.4f}")
    print(f"   SSI (cropping): {ssi_crop['ssi']:.4f}")
    print(f"   CFI (original): {ssi_bright['cfi_original']:.6f}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("\n❌ ERROR:", e)
        print("\nQuick fixes:")
        print("1) Check your image filename matches IMG_PATH exactly.")
        print("2) Run: pip install networkx scikit-image matplotlib opencv-python scikit-learn numpy")
        print("3) Make sure you're running inside the GraphProject folder.")
        sys.exit(1)