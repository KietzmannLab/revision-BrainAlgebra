import random
import textwrap
from pathlib import Path
import pickle
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import config as cfg


#thr = 50
#pert = "outdoor scene"
concepts = ["man","woman","indoor scene", "outdoor scene","day", "night","summer","winter","sad","happy","crowded","empty"]
# for thr 75 need "sad","happy","crowded","empty"

 

def plot_star(subj, thr, concepts, split):
    print(f"[Info] Plotting star plot for subject {subj}, threshold {thr}")
    scaling = 2
    N = 100
    base = cfg.get_path("models_path", split, subj) / "encoding" / f"algebra_l2_SINGLE_thr_{thr}" / "fmri"

    decoded = {}
    for c in concepts:
        path = base / f"{c}_thr_{thr}" / "decoded_images.npy"
        decoded[c] = np.load(path, mmap_mode="r")

    tgt_dir = cfg.get_path("figures_path", subj, split) / "results_star" / f"thr{thr}" / f"scale{scaling}"
    tgt_dir.mkdir(parents=True, exist_ok=True)

    for tgt_idx in range(N):
        img_center = decoded[concepts[0]][tgt_idx, 4]
        img_endpoints = [decoded[c][tgt_idx, 4 + scaling] for c in concepts]

        # Create a figure and axis with equal aspect ratio
        fig, ax = plt.subplots(figsize=(24,24))
        ax.set_aspect('equal')

        # Define angles for the arrows and images (12 equally spaced angles)
        theta = np.linspace(0, 2 * np.pi, num=12, endpoint=False)

        # Parameters for arrows
        arrow_length = 1.2
        arrow_dx = arrow_length * np.cos(theta)
        arrow_dy = arrow_length * np.sin(theta)

        # Draw arrows pointing outward from the central point (before drawing the central image)
        for i in range(12):
            ax.arrow(
                0, 0, arrow_dx[i], arrow_dy[i],
                head_width=0.05, head_length=0.1, fc='k', ec='k', length_includes_head=True,
                zorder=1  # Lower zorder to place arrows behind images
            )


        # Add labels directly on the arrows
        text_distance = 2*arrow_length / 3  # Place text halfway along the arrow

        offset = 0.1 # Offset distance from the arrow
        for i in range(12):
            # Calculate offset position slightly above the arrow direction
            x_label = (text_distance + offset) * np.cos(theta[i])
            y_label = (text_distance + offset) * np.sin(theta[i])

            # Rotate text to align with arrow direction (convert to degrees and adjust for correct orientation)
            angle = np.degrees(theta[i])
            # ax.text(
            #     x_label, y_label, concepts[i],
            #     rotation=angle,
            #     rotation_mode='anchor',  # Keep text aligned with the arrow
            #     ha='center', va='center',
            #     fontsize=12, zorder=4,
            #     bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1)  # Optional: background for better visibility
            # )
            # Rotate text to align with arrow direction (convert to degrees and adjust for correct orientation)
            angle = np.degrees(theta[i])
            if (angle > 180 and angle <= 270) or (angle > 90 and angle <= 180) :
                angle -=180
            ax.text(
                x_label, y_label, concepts[i],
                rotation=angle,
                rotation_mode='anchor',  # Keep text aligned with the arrow
                ha='center', va='center',
                fontsize=18, zorder=6,
                bbox=dict(facecolor='white', alpha=1, edgecolor='none', pad=1)  # Optional: background for better visibility
            )

        # Generate a placeholder central image (replace with your own image as needed)
        ax.imshow(img_center, extent=[-0.5, 0.5, -0.5, 0.5], zorder=3)  # Higher zorder

        # Positions for the outer images
        R_image = 1.5
        x_image = R_image * np.cos(theta)
        y_image = R_image * np.sin(theta)

        # Create placeholder images with different colors
        # colors = [
        #     'red', 'green', 'blue', 'yellow', 'cyan', 'magenta',
        #     'orange', 'purple', 'brown', 'pink', 'gray', 'olive'
        # ]


        # Display the outer images at the end of each arrow
        image_size = 0.5
        for i in range(12):
            x = x_image[i]
            y = y_image[i]
            extent = [
                x - image_size / 2, x + image_size / 2,
                y - image_size / 2, y + image_size / 2
            ]
            ax.imshow(img_endpoints[i], extent=extent, zorder=3)  # Set zorder appropriately

        # Set plot limits and remove axes for a cleaner look
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.axis('off')
        plt.savefig(tgt_dir / f"{tgt_idx}.png")
        plt.savefig(tgt_dir / f"{tgt_idx}.pdf", format="pdf")
        plt.close(fig)

