import numpy as np
import pandas as pd
from laion_fmri.config import dataset_initialize
from laion_fmri.subject import load_subject
from pathlib import Path
from skimage.transform import resize
from datetime import datetime
import config as cfg
from laion_fmri.splits import get_train_test_ids 


'''
argument: subject number, split
betas are averaged for each trial in laiongeneral ROI and saved as train and test numpy files
split = "shared_unique":
    train set -> average of betas for unique trials (pictures only shown to that participant)
    test set -> average of betas for shared trials (pictures shown to all participants)
split = "tau":
    train/test ids come from get_train_test_ids (80/20 over all images, regardless of label prefix)
image array are extracted per trial, resized to fit BrainAlgebra data, and saved as numpy file with order == fmri
'''

#set up directories
DATA_DIR = "/share/klab/datasets/optimized_datasets/laion_fmri_data"
dataset_initialize(DATA_DIR)

def resize_images(img_all):   #img_all = (trial, dim, dim, rgb)
    new_height = 425
    new_width = 425
    new_img=[]

    for i in range(len(img_all)):
        image = img_all[i]
        target_shape = (new_height, new_width, image.shape[2])
        resized_np_array_float = resize(image, target_shape, anti_aliasing=True)
        resized_np_array_uint8 = (resized_np_array_float * 255).astype(np.uint8)
        new_img.append(resized_np_array_uint8)
    img_all_new = np.stack(new_img, axis=0)
    return img_all_new
    

def load_images(sub, sessions):
    img_all = []
    for ses in sessions:
        img_ses = sub.images.array(session=ses) #(trials, dim, dim, rgb)
        img_all.append(img_ses)
    img_all = np.concatenate(img_all, axis = 0)
    print(f"[INFO] Collected all Image data, shape: {img_all.shape}")
    return img_all

def get_images_for_mask(img_all, trials_info, mask):
    # one image per unique label, sorted alphabetically (same order as groupby('label'))
    labels = trials_info['label'].to_numpy()[mask]
    trial_idx = np.flatnonzero(mask)                      # positions of the masked trials in img_all
    _, first_idx = np.unique(labels, return_index=True)   # first occurrence of each label, in sorted label order
    imgs = img_all[trial_idx[first_idx]]
    imgs = resize_images(imgs)
    print(f"[INFO] Resized Image data, new shape: {img_all.shape}")
    return imgs

def save_avg_fmri_data(subj=1, split="shared_unique"):
    starttime = datetime.now()
    out_dir = cfg.get_path("processed_data", split, subj)
    sub = load_subject(f"sub-{subj:02d}")
    sessions = sub.get_sessions()
    #sessions = "ses-01", "ses-02"
    print(f"[INFO] Loading LAION-fMRI data for Subject {subj}, split: {split}\n\tSessions: {', '.join(sessions)}")
    betas_per_ses  = sub.get_betas(session=sessions, roi="laiongeneral")
    trials_per_ses = sub.get_trial_info(session=sessions)
    betas       = np.concatenate(list(betas_per_ses.values()), axis=0)
    trials_info = pd.concat(list(trials_per_ses.values()), ignore_index=True)

    if split == "tau":
        train_ids, test_ids = get_train_test_ids(split, pool=f"sub-{subj:02d}")
        train_mask = trials_info['label'].isin(train_ids).to_numpy()
        test_mask  = trials_info['label'].isin(test_ids).to_numpy()
    else:
        train_mask = trials_info['label'].str.startswith('unique').to_numpy()
        test_mask  = trials_info['label'].str.startswith('shared').to_numpy()

    img_all = load_images(sub=sub, sessions=sessions)

    betas_train = betas[train_mask]
    print(f"[INFO] Collected all Betas for train, shape: {betas_train.shape}")
    trials_train = trials_info[train_mask]

    betas_train_df = pd.DataFrame(betas_train)
    betas_train_df['label'] = trials_train['label'].values
    avg_betas_train = betas_train_df.groupby('label').mean()
    print(f"[INFO] Averaged beta values for train data, trials: {len(avg_betas_train)}")

    #save a np array for the fmri averaged betas and one for the png filenames (maybe change later to already include the stimulus)
    fmri_avg_train = avg_betas_train.to_numpy()
    np.save(out_dir / f"laion_train_fmriavg_laiongeneral_sub{subj:02d}.npy", fmri_avg_train)
    print("[INFO] Saved averaged fMRI activity for train data")

    img_train = get_images_for_mask(img_all, trials_info, train_mask)    
    assert len(img_train) == len(fmri_avg_train)

    np.save(out_dir / f"laion_train_stim_sub{subj:02d}.npy", img_train)
    print("[INFO] Saved image data for train data")

    betas_test = betas[test_mask]
    print(f"[INFO] Collected all Betas for test, shape: {betas_test.shape}")
    trials_test = trials_info[test_mask]

    betas_test_df = pd.DataFrame(betas_test)
    betas_test_df['label'] = trials_test['label'].values
    avg_betas_test = betas_test_df.groupby('label').mean()
    avg_betas_test = avg_betas_test.sort_index()  #xxx
    print(f"[INFO] Averaged beta values for test data, trials: {len(avg_betas_test)}")

    fmri_avg_test = avg_betas_test.to_numpy()
    np.save(out_dir / f"laion_test_fmriavg_laiongeneral_sub{subj:02d}.npy", fmri_avg_test)
    print("[INFO] Saved averaged fMRI activity for test data")

    img_test = get_images_for_mask(img_all, trials_info, test_mask)
    assert len(img_test) == len(fmri_avg_test)

    np.save(out_dir / f"laion_test_stim_sub{subj:02d}.npy", img_test)
    print("[INFO] Saved image data for test data")
    endtime = datetime.now()
    total_time = endtime - starttime
    print("[INFO] Total Time elapsed:", total_time)


#save_avg_fmri_data(subj=1, split="tau")



#optional cahnges
# - make mask an argument
# - make session an argument