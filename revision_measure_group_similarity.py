import numpy as np
from pathlib import Path
import pickle
from PIL import Image   
from PIL import ImageFile
import matplotlib.pyplot as plt
import tqdm
from os.path import join as opj
import glob
from transformers import AutoProcessor, CLIPModel
import torch
import random
import config as cfg


def measure_similarity(subj, split):
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load CLIP model and processor
    discriminator = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    difference_pairs=[("man","woman"),("indoor scene","outdoor scene"),("day","night"),("summer","winter"),("sad","happy"), ("crowded","empty")]  #("cat","dog"), ("still", "moving"), ("left","right"), ("top","down")
    unrolled_concepts=  [item for pair in difference_pairs for item in pair]
    all_results_sub = {}
    

    for sub in subj:
        # Thresholds and coordinate values
        results_dir = cfg.get_path("models_path", split, sub)   #moved here, original code outside loop, probs notebook behaviour
        thrs = [0, 25, 50, 75, 90, 95]
        original_coords = (1550, 150, 1760, 410)
        stim_coords = (370, 150, 370+210, 410)
        coords_list = {
            "minus_seven": (605, 150, 605+210, 410),
            "minus_five": (840, 150, 840+210, 410),
            "minus_three": (1075, 150, 1075+210, 410),
            "minus_one": (1315, 150, 1315+210, 410),
            "original": original_coords,  # Include original coordinates
            "plus_one": (1790, 150, 1790+210, 410),
            "plus_three": (2025, 150, 2025+210, 410),
            "plus_five": (2260, 150, 2260+210, 410),
            "plus_seven": (2495, 150, 2495+210, 410)
        }

        T = 0.1 

        # Initialize results dictionary
        all_results = {}
        with torch.no_grad():
            for thr in thrs:
                print(f"Processing threshold: {thr}")
                all_results[thr] = dict()
                for pair in unrolled_concepts:  # You should have this defined with your concept pairs
                    print(pair)
                    all_results[thr][pair] = dict()

                    algebra_dir = f"{results_dir}/encoding/algebra_l2_SINGLE_thr_{thr}/fmri/{pair}_thr_{thr}"
                    images = [Image.open(f"{algebra_dir}/algebra_{i}.png") for i in range(len(glob.glob(opj(algebra_dir,"*.png")))-1)]
                    # Encode the original image
                    original_img = images[0].crop(original_coords)
                    inputs = processor(images=[original_img], return_tensors="pt", padding=True)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    original_img_embeds = discriminator.get_image_features(inputs["pixel_values"]).cpu()
                    original_img_embeds_norm = torch.nn.functional.normalize(original_img_embeds, p=2, dim=1)

                    # Crop and process images for each coordinate, including the original
                    for key, coords in coords_list.items():  #instead of coordinate its every 9th img
                        cropped_images = [img.crop(coords) for img in images]

                        # Encode images with CLIP
                        img_embeds = []
                        BS = 128
                        with torch.no_grad():
                            for batch_idx in tqdm.trange(0, len(cropped_images)//BS+1, 1):
                                batch = cropped_images[batch_idx*BS:(batch_idx+1)*BS]
                                inputs = processor(images=batch, return_tensors="pt", padding=True)
                                inputs = {k: v.to(device) for k, v in inputs.items()}
                                emb = discriminator.get_image_features(inputs["pixel_values"]).cpu()
                                img_embeds.append(emb)

                        img_embeds = torch.cat(img_embeds, 0)
                        all_results[thr][pair][key] = img_embeds

                    # Compute text embeddings
                    inputs = processor(text=[pair], return_tensors="pt", padding=True)
                    txt_embeds = discriminator.get_text_features(inputs["input_ids"].to(device)).cpu()

                    # Calculate similarities and store results
                    for key in coords_list.keys():
                        img_embeds = all_results[thr][pair][key]

                        # Normalize the embeddings
                        img_embeds_norm = torch.nn.functional.normalize(img_embeds, p=2, dim=1)
                        txt_embeds_norm = torch.nn.functional.normalize(txt_embeds, p=2, dim=1)

                        # Compute cosine similarity with text
                        cosine_sim = img_embeds_norm @ txt_embeds_norm.T

                        # Compute cosine similarity with the original image
                        original_img_cosine_sim = img_embeds_norm @ original_img_embeds_norm.T

                        # Concatenate similarities horizontally
                        combined_cosine_sim = torch.cat((cosine_sim, original_img_cosine_sim), dim=1)

                        # Apply softmax to obtain probabilities
                        # probs = torch.nn.functional.softmax(combined_cosine_sim/T, dim=1)

                        all_results[thr][pair][key] = combined_cosine_sim.numpy()

                        
        all_results_sub[sub] = all_results

    
    with open(cfg.get_group_path("similarity_data_path", split) / f"similarity_data.pkl", "wb") as f:
        pickle.dump(all_results_sub, f)


def compute_baseline(subj, split):
    N = 100
    base_thr = 0
    original_coords = (1550, 150, 1760, 410)
    difference_pairs=[("man","woman"),("indoor scene","outdoor scene"),("day","night"),("summer","winter"),("sad","happy"), ("crowded","empty")]  #,("cat","dog"), ("still", "moving"), ("left","right"), ("top","down"), 
    unrolled_concepts=  [item for pair in difference_pairs for item in pair]

    train_img_embeds = torch.load(cfg.get_path("embeds_path", split, subj)/ f"image_embeds_subject-{subj:02d}.pt").float().cpu()
    results_dir = cfg.get_path("models_path", split, subj)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    discriminator = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")

    random.seed(42) 

    baselines = {}
    with torch.no_grad():
        for pair in tqdm.tqdm(unrolled_concepts):
            baselines[pair] = dict()
            algebra_dir = f"{results_dir}/encoding/algebra_l2_SINGLE_thr_{base_thr}/fmri/{pair}_thr_{base_thr}"
            images = [Image.open(f"{algebra_dir}/algebra_{i}.png") for i in range(len(glob.glob(opj(algebra_dir,"*.png")))-1)]

            original_img =  [img.crop(original_coords) for img in images]
            inputs = processor(images=original_img, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            original_img_embeds = discriminator.get_image_features(inputs["pixel_values"]).cpu()
            original_img_embeds_norm = torch.nn.functional.normalize(original_img_embeds, p=2, dim=1)

            ## sample 100 random images from train_img_embeds
            indices = random.sample(range(len(train_img_embeds)), 100)
            sampled_embeds = train_img_embeds[indices]
            sampled_embeds_norm = torch.nn.functional.normalize(sampled_embeds, p=2, dim=1)

            # just do cosine similarity
            baseline_sim = (original_img_embeds_norm @ sampled_embeds_norm.T)
            baselines[pair]["baseline_img_similarities_mean"] = baseline_sim.mean(1)
            baselines[pair]["baseline_img_similarities_std"] = baseline_sim.std(1)

            # Compute text embeddings
            inputs = processor(text=[pair], return_tensors="pt", padding=True)
            txt_embeds = discriminator.get_text_features(inputs["input_ids"].to(device)).cpu()
            txt_embeds_norm = torch.nn.functional.normalize(txt_embeds, p=2, dim=1)

            # compute text sim with embeddings
            concept_sim = (txt_embeds_norm @ sampled_embeds_norm.T)
            baselines[pair]["baseline_concept_similarities_mean"] = concept_sim.mean(1)
            baselines[pair]["baseline_concept_similarities_std"] = concept_sim.std(1)

    baselines_aggregated = {}

    img_sim_mean=[]
    img_sim_std=[]
    concept_sim_mean=[]
    concept_sim_std=[]

    for pair in unrolled_concepts:
        img_sim_mean.append(baselines[pair]["baseline_img_similarities_mean"])
        img_sim_std.append(baselines[pair]["baseline_img_similarities_std"])
        concept_sim_mean.append(baselines[pair]["baseline_concept_similarities_mean"])
        concept_sim_std.append(baselines[pair]["baseline_concept_similarities_std"])
        
    baselines_aggregated = {"baseline_img_similarities_mean": torch.stack(img_sim_mean).mean(0),
                            "baseline_img_similarities_std": torch.stack(img_sim_std).mean(0),
                            "baseline_concept_similarities_mean": torch.stack(concept_sim_mean).mean(0),
                            "baseline_concept_similarities_std": torch.stack(concept_sim_std).mean(0),
                        }



    with open(cfg.get_path("similarity_data_path", split, subj) / "baselines.pkl", "wb") as f:
        pickle.dump({k: v.numpy() for k, v in baselines_aggregated.items()},f)


#measure_similarity(subj=[1], split="shared_unique")
measure_similarity(subj=[1,2,3,4,5], split="shared_unique")
compute_baseline(subj=1, split="shared_unique")