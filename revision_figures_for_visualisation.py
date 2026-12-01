import random
import textwrap
from pathlib import Path
import pickle
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import config as cfg
import pandas as pd
from laion_fmri.config import dataset_initialize
from laion_fmri.subject import load_subject
from datetime import datetime
import nibabel as nib
import nilearn
import nilearn.image
import nilearn.plotting
import numpy as np
import torch
import tqdm
from os.path import join as opj
import matplotlib.image as mpimg


'''
plot_star
   - plots decoded images in the style of Fig. 3 and Fig. 4
plot_brain_figures plot
   - plots voxel activation for a given threshold
arrange_brain_figures
   - arranges voxel activation plots as in Fig. 6
   - can be called from plot_brain_figures directly
'''


def plot_star(subj, concepts, thr=50, split="shared_unique"):
    print(f"[Info] Plotting star plot for subject {subj}, threshold {thr}")
    scaling = 2
    N = 100
    base = cfg.get_path("models_path", split, subj) / "encoding" / f"algebra_l2_SINGLE_thr_{thr}" / "fmri"

    decoded = {}
    for c in concepts:
        path = base / f"{c}_thr_{thr}" / "decoded_images.npy"
        decoded[c] = np.load(path, mmap_mode="r")

    tgt_dir = cfg.get_path("figures_path", split, subj) / "results_star" / f"thr{thr}" / f"scale{scaling}"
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


def arrange_brain_figures(subj, split, target_thr):
    plot_dir = cfg.get_path("figures_path", split, subj) / "brain_figures" / f"thr{target_thr}"


    concepts = ["man","woman","crowded","empty", "summer","winter","happy" ,"sad", "indoor scene","outdoor scene","day","night"]

    fig, axes = plt.subplots(6, 2, figsize=(12, 15))
    axes = axes.ravel(order="F")

    for ax, concept in zip(axes, concepts):
        img = mpimg.imread(plot_dir / f"pertubation_img_{concept}.png")
        ax.imshow(img)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(plot_dir / "brain_figures_arranged.png", dpi=200, bbox_inches="tight")
    plt.close(fig)



def plot_brain_figures(subj, concepts, target_thr=90, split="shared_unique", arrange_figures=False):
    random.seed(42)
    print(f"[INFO] Loading data to plot brain figures for subject {subj}, threshold {target_thr}")
    processed_data_path = cfg.get_path("processed_data", split, subj)
    test_fmri = np.load(processed_data_path / f"laion_test_fmriavg_laiongeneral_sub{subj:02d}.npy")
    test_imgs = np.load(processed_data_path / f"laion_test_stim_sub{subj:02d}.npy")

    indices = sorted(random.sample(range(len(test_fmri)), 100))
    stims = test_imgs[indices]

    fmri_test_data = test_fmri[indices]

    print(test_fmri.mean(0)[:5], test_fmri.std(0)[:5])

    DATA_DIR = "/share/klab/datasets/optimized_datasets/laion_fmri_data"
    dataset_initialize(DATA_DIR)

    tgt_dir = cfg.get_path("roi_mask_path", split, subj) #subject_path(ROI_PATH, subj)
    plot_dir = cfg.get_path("figures_path", split, subj) / "brain_figures" / f"thr{target_thr}"  #subject_path(ROI_PLOTS, subj)
    plot_dir.mkdir(parents=True, exist_ok=True)
    sub = load_subject(f"sub-{subj:02d}")
    roi_mask = sub.get_roi_mask("laiongeneral")
    roi_file = tgt_dir / "laiongeneral_roi.nii.gz"
    sub.to_nifti(roi_mask.astype(np.float32), roi_file)
    print(f"[INFO] Saved roi file for subject {subj}")

    roi_img = nib.load(roi_file)
    roi = roi_img.get_fdata()
    print(roi.shape, np.unique(roi), int(roi.sum()), int(roi_mask.sum()))
    coordinates=np.array(np.where(roi==1)).T

    nsdroi = nilearn.image.math_img("img > 0", img=roi_img)
    img_mean = roi_img
    data = roi
    vox_mm = sub.get_voxel_coordinates()
    vox = np.round(nib.affines.apply_affine(np.linalg.inv(roi_img.affine), vox_mm)).astype(int)

    # train_fmri = np.load(processed_data_path / f"laion_train_fmriavg_laiongeneral_sub{subj:02d}.npy")
    # mu = train_fmri.mean(0)
    # sd = train_fmri.std(0)  + 1e-8 
    # del train_fmri
    subj_path=cfg.get_path("models_path", split, subj)
    mean=torch.load(subj_path / "train_fmri_mean.pt").numpy()
    std=torch.load(subj_path / "train_fmri_std.pt").numpy()

    base_pattern = (fmri_test_data[0] - mean) / std
    base_map=np.zeros(data.shape)

    for v,(x,y,z) in enumerate(coordinates):
        base_map[x,y,z]=base_pattern[v]

    base_map=nib.Nifti1Image(base_map,affine=img_mean.affine)
    base_map=nilearn.image.threshold_img(base_map,threshold=0,cluster_threshold=0,mask_img=nsdroi)

    vals = base_map.get_fdata()[vox[:,0], vox[:,1], vox[:,2]].astype(np.float32)
    nib.save(sub.to_template(vals, "MNI305"), opj(tgt_dir, "base_concept.nii.gz"))


    display = nilearn.plotting.plot_glass_brain(opj(tgt_dir, "base_concept.nii.gz"))
    display.savefig(opj(plot_dir, f"base_pattern.png"))

    base_MNI = nib.load(opj(tgt_dir, "base_concept.nii.gz"))
    print(f"[INFO] Saved Base Concept plot for subject {subj}, threshold {target_thr}")

    pert_dir = subj_path / "encoding" / f"algebra_l2_SINGLE_thr_{target_thr}" / "fmri"

    for concept in tqdm.tqdm(concepts):
        pert = torch.load(opj(pert_dir,f"{concept}_thr_{target_thr}",f"diff_99.pt")) ## pert are same for all base patterns
        pertn = np.asarray(pert).ravel()
        print(concept, pertn.shape, pertn.min(), pertn.max(), np.count_nonzero(pertn), pertn[:3])
        thresholded_map=np.zeros(data.shape)

        for v,(x,y,z) in enumerate(coordinates):
            thresholded_map[x,y,z]=pert[v]

        thresholded_map=nib.Nifti1Image(thresholded_map,affine=img_mean.affine)
        thresholded_map=nilearn.image.threshold_img(thresholded_map,threshold=0,cluster_threshold=20,mask_img=nsdroi)

        vals = thresholded_map.get_fdata()[vox[:,0], vox[:,1], vox[:,2]].astype(np.float32)
        nib.save(sub.to_template(vals, "MNI305"), opj(tgt_dir, f"{concept}_thr_{target_thr}.nii.gz"))

        added = nib.load(opj(tgt_dir,f"{concept}_thr_{target_thr}.nii.gz")) 

        final_sum = nilearn.image.math_img("img1+4*img2",img1=base_MNI,img2=added)

        nib.save(final_sum,opj(tgt_dir,f"FINAL_{concept}_thr_{target_thr}.nii.gz"))

        vmin = -1.2
        vmax = 1.2

        display = nilearn.plotting.plot_glass_brain(opj(tgt_dir,f"{concept}_thr_{target_thr}.nii.gz"),title=concept, plot_abs=False, cmap = "cold_white_hot", vmin=vmin, vmax=vmax)
        display.savefig(opj(plot_dir, f"pertubation_img_{concept}.png"))

        display.close()

        display = nilearn.plotting.plot_glass_brain(opj(tgt_dir,f"FINAL_{concept}_thr_{target_thr}.nii.gz"),title=concept,plot_abs=False, cmap = "cold_white_hot", vmin=vmin, vmax=vmax)
        display.savefig(opj(plot_dir, f"FINAL_img_{concept}.png"))
        print(f"[INFO] Saved  Concept plot for subject {subj}, threshold {target_thr}, concept {concept}")

        display.close()

    if arrange_figures:
        print(f"[INFO] Arranging brain figures for subject {subj}, threshold {target_thr}")
        arrange_brain_figures(subj=subj, split=split, target_thr=target_thr)

    print("done")


concepts = ["man","woman","indoor scene", "outdoor scene","day", "night","summer","winter","sad","happy","crowded","empty"]

#plot_star(subj=1, concepts=concepts)
plot_brain_figures(subj=1, concepts=concepts, arrange_figures=True)