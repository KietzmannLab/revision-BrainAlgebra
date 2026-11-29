from pathlib import Path

SHARE_PATH = Path("/share/klab/labstudents/jmihatsch")
SUBJECT_PREFIX = "subj{subject:02d}"

SPLITS = {
    "shared_unique": "shared_unique_split",
    "tau":           "tau_split",
}


FOLDERS = {
    "processed_data": "processed_data",
    "embeds_path": "embeds",
    }


def get_path(folder, split, subject=None):
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}', choose from {list(SPLITS)}")
    path = SHARE_PATH / SPLITS[split] / FOLDERS[folder]

    if subject is not None:
        path = path / SUBJECT_PREFIX.format(subject=subject)

    path.mkdir(parents=True, exist_ok=True)
    return path


'''
PROCESSED_DATA = BASE_PATH / "processed_data"


def subject_path(root, subject, split):
    path = root / SUBJECT_PREFIX.format(subject=subject)
    path.mkdir(parents=True, exist_ok=True)
    return path

def processed_data_path(subject, split):
    return subject_path(PROCESSED_DATA, subject, split)




#old

EMBEDS_PATH = BASE_PATH / "embeds"
ROI_PATH = BASE_PATH / "roi_mask"
FMRI_ALGEBRA_PATH = BASE_PATH / "fmri_algebra"
SIMILARITY_DATA_PATH = PROCESSED_DATA / "similarity_analysis_data"



# Figures
FIGURES_PATH = BASE_PATH / "figures"

COMPARISON_PLOTS = FIGURES_PATH / "comparison_plots"
COMPARISON_PLOTS_ALEX = FIGURES_PATH / "comparison_plots_alex"
DIFFUSION_PLOTS = FIGURES_PATH / "diffusion_plots"
SIMILARITY_ANALYSIS_PLOTS = FIGURES_PATH / "similarity_analysis_plots"
STAR_PLOTS = FIGURES_PATH / "star_plots"
CONCEPT_IMAGES = FIGURES_PATH / "concept_images"
ROI_PLOTS = FIGURES_PATH / "roi_plots"

# Images
IMAGES_PATH = BASE_PATH / "reconstructed_images"

VDVAE_IMAGES = IMAGES_PATH / "vdvae_images"
DIFFUSER_IMAGES = IMAGES_PATH / "diffuser_images"


#formating functions


def difference_path(subj, pert=None, thr=None):
    path = subject_path(FMRI_ALGEBRA_PATH, subj)

    if pert is not None:
        path = path / f"{pert}_thr_{thr}"

    path.mkdir(parents=True, exist_ok=True)
    return path'''