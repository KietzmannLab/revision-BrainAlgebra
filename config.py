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
    "models_path" : "models",
    "figures_path" : "figures",
    "roi_mask_path" : "roi_mask",
    "similarity_data_path" : "similarity_data"
    }


def get_group_path(folder, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}', choose from {list(SPLITS)}")
    path = SHARE_PATH / SPLITS[split] / FOLDERS[folder]
    path.mkdir(parents=True, exist_ok=True)
    return path

def get_path(folder, split, subject=None):
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}', choose from {list(SPLITS)}")
    path = SHARE_PATH / SPLITS[split] / FOLDERS[folder]

    if subject is not None:
        path = path / SUBJECT_PREFIX.format(subject=subject)

    path.mkdir(parents=True, exist_ok=True)
    return path
