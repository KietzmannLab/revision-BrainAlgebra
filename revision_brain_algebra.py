import numpy as np
from transformers import AutoProcessor, CLIPModel
import os
from os.path import join as opj
import matplotlib.pyplot as plt
import torch
from autoencoder import *
from pathlib import Path
import random
from revision_run_algebra_on_brain_space import run_algebra_experiment_on_brain_space_single_pert
import config as cfg
from decoding import *
#from decoding import BrainDiffuserPretrainedDecoder


def brain_algebra(subj, split, thrs):
    device="cuda"
    subj_path=cfg.get_path("models_path", split, subj)
    processed_data_path = cfg.get_path("processed_data", split, subj)
    train_fmri = np.load(processed_data_path / f"laion_train_fmriavg_laiongeneral_sub{subj:02d}.npy")
    test_fmri = np.load(processed_data_path / f"laion_test_fmriavg_laiongeneral_sub{subj:02d}.npy")
    
    train_imgs = np.load(processed_data_path / f"laion_train_stim_sub{subj:02d}.npy")
    test_imgs = np.load(processed_data_path /  f"laion_test_stim_sub{subj:02d}.npy")
    img_embeds = torch.load(cfg.get_path("embeds_path", split, subj) / f"image_embeds_subject-{subj:02d}.pt")  #from revision_encode_images.py

    mean=torch.load(subj_path / "train_fmri_mean.pt").numpy()
    std=torch.load(subj_path / "train_fmri_std.pt").numpy()
    test_fmri = (test_fmri - mean) / std  
    train_fmri = (train_fmri - mean) / std

    discriminator = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")

    difference_pairs=[("man","woman"),("indoor scene","outdoor scene"),("day","night"),("summer","winter"),("sad","happy"), ("crowded","empty")]  #,("cat","dog"), ("still", "moving"), ("left","right"), ("top","down")
    modality="fmri"
    N=100
    thr_outputs=[]
    
    brain_decoder=BrainDiffuserPretrainedDecoder(subj_path=subj_path,device=device)

    random.seed(42)
    indices = sorted(random.sample(range(len(test_fmri)), 100))
    prompts = test_fmri[indices]
    stims = test_imgs[indices]


    for thr in thrs: #[0, 25, 50, 75, 90, 95]:
        print(f"INFO thr: {thr}") 
        out_dir = cfg.get_path("models_path", split, subj) / "encoding" / f"algebra_l2_SINGLE_thr_{thr}"
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs = {} 

        for diff in difference_pairs:

            positive, negative = diff 
            
            inputs = processor(text=[positive, negative],return_tensors="pt", padding=True) 
            txt_embeds=discriminator.get_text_features(inputs["input_ids"]) 

            probs = (img_embeds@txt_embeds.T).softmax(1) 
            pos_indices = probs[:,0].argsort()[-N:].detach().numpy() 
            neg_indices = probs[:,1].argsort()[-N:].detach().numpy() 
            fmri_negative=train_fmri[neg_indices][:N].mean(0) 
            fmri_positive=train_fmri[pos_indices][:N].mean(0)

            for pert,fmri_pert in zip(diff,[fmri_positive,fmri_negative]): 
                print("[INFO] Running", pert) 
                target_dir = out_dir / modality / f"{pert}_thr_{thr}"
                target_dir.mkdir(parents=True, exist_ok=True)
                outputs[f"{pert}"] = {} 
                
                if pert == positive: 
                    grid_images = train_imgs[pos_indices][::-1]
                    title = f"Positive Images for {positive} (thr={thr})"
                else: 
                    grid_images = train_imgs[neg_indices][::-1]
                    title = f"Negative Images for {negative} (thr={thr})"

                fig, axes = plt.subplots(10, 10, figsize=(20, 20)) 
                fig.suptitle(title, fontsize=30) 
                for img, ax in zip(grid_images[:100], axes.flat): 
                    ax.imshow(img)  
                    ax.axis('off') 
                plt.savefig(target_dir / f"{pert}_images_grid_new.png") 
                plt.close(fig)

                decoded_images = []
                for i, (prompt, stim) in enumerate(list(zip(prompts, stims))):

                    plain_decoded, algebra_imgs, fmri_difference, fig = run_algebra_experiment_on_brain_space_single_pert(
                        brain_decoder=brain_decoder,
                        fmri_inputs=prompt,
                        kind=modality,
                        pert=pert,
                        fmri_pert= fmri_pert,
                        fmri_stim=stim,
                        thr_perc=thr,
                        split=split
                    )

                    torch.save(fmri_difference, opj(target_dir, f"diff_{i}.pt"))
                    fig.savefig(opj(target_dir, f"algebra_{i}.png"))
                    #svg_filename = opj(target_dir, f"algebra_{i}.svg")
                    #fig.savefig(svg_filename, format='svg', dpi=300)
                    plt.close(fig)

                    #Store results in the dictionary
                    # outputs[f"{pert}"][i]= {
                    #     "fmri_difference": fmri_difference,
                    #     "algebra_imgs": algebra_imgs,
                    #     "plain_decoded": plain_decoded,
                    #     "figure": fig,
                    #     "pos_num": len(pos_indices),
                    #     "neg_num": len(neg_indices)
                    # }
                    decoded_images.append(np.stack([np.asarray(im) for im in algebra_imgs]).astype(np.uint8))  # (9, H, W, 3)
                
                np.save(target_dir / "decoded_images", np.stack(decoded_images))


                #thr_outputs.append(outputs)

# for subj in (1,3,5,6,7):
#     brain_algebra(subj)

#brain_algebra(1)

#for sbatch
subjects = [1, 3, 5, 6, 7]
thr_list = [0, 25, 50, 75, 90, 95]

task = int(sys.argv[1])            # 0..29
subj = subjects[task // len(thr_list)]
thr  = thr_list[task % len(thr_list)]
split = "shared_unique"

brain_algebra(subj, split, thrs=[thr])