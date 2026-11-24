"""
Training code for the Brain-Diffuser-style decoder used in Brain Algebra.

This produces every file that `decoding.BrainDiffuserPretrainedDecoder` loads
from `subj_path`:

    <out_dir>/
        train_fmri_mean.pt, train_fmri_std.pt        # voxel-wise z-scoring stats (train set)
        latent_adjust_values.sav                     # mean/std of TRUE VDVAE latents (train set), per layer
        predicted_latent_stats.sav                   # mean/std of PREDICTED VDVAE latents (train set), per layer
        clip_img_embeds_mean.pt, clip_img_embeds_std.pt   # mean/std of TRUE CLIP-vision tokens (train set)
        clip_txt_embeds_mean.pt, clip_txt_embeds_std.pt   # mean/std of TRUE CLIP-text tokens (train set)
        predicted_img_emb_mean.pt, predicted_img_emb_std.pt  # mean/std of PREDICTED CLIP-vision tokens (train set)
        predicted_txt_emb_mean.pt, predicted_txt_emb_std.pt  # mean/std of PREDICTED CLIP-text tokens (train set)
        decoding/
            brain_to_vdvae_latent_ridge_{0..30}.sav  # one sklearn Ridge per VDVAE layer
            brain_to_img_emb_ridge_{0..256}.sav      # one sklearn Ridge per CLIP-vision token
            brain_to_txt_emb_ridge_{0..76}.sav       # one sklearn Ridge per CLIP-text token

Notes / differences w.r.t. the original Brain-Diffuser code
-----------------------------------------------------------
* All ridge models are fit on z-scored fMRI (train mean/std, see `train_fmri_mean.pt`).
* VDVAE: the first 31 latent layers of the ImageNet-64 VDVAE are regressed separately
  (alpha=5e4), latents are clamped to [-10, 10].
* CLIP features are the token embeddings produced by Versatile Diffusion's own
  encoders (`_encode_image_prompt`, 257x768; `_encode_text_prompt`, 77x768),
  one Ridge per token (alpha=6e4 for vision, 1e5 for text).
* At decoding time predictions are re-standardised with the statistics of the
  predictions on the TRAIN set (`predicted_*`) and rescaled to the statistics of
  the true features (`latent_adjust_values`, `clip_*_embeds_*`). Brain-Diffuser
  instead uses the statistics of the predictions on the test set.
* `vae_weights` / `vae_hyper` are the ImageNet-64 VDVAE checkpoint
  (imagenet64-iter-1600000-model-ema.th) and a pickled dict of its hyper-parameters
  (the `imagenet64` preset in hps.py).

Usage (NSD, data prepared with the Brain-Diffuser scripts):

    python train_decoder.py --sub 1 --data_dir /path/to/brain-diffuser/data/processed_data/subj01 \
        --vae_weights /path/to/vdvae/imagenet64-iter-1600000-model-ema.th \
        --vae_hyper /path/to/vdvae/H.sav --out_dir models/subj01
"""

import argparse
import os
import pickle
from os.path import join as opj

import numpy as np
import torch
import torchvision
import tqdm
from PIL import Image
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, Dataset

from hps import Hyperparams
from vae import VAE
from versatile_diffusion_dual_guided_fake_images import VersatileDiffusionDualGuidedFromCLIPEmbeddingPipeline

to_pil = torchvision.transforms.ToPILImage()

VDVAE_SHAPES = {0: (16, 1, 1), 1: (16, 1, 1),
                **{k: (16, 4, 4) for k in range(2, 6)},
                **{k: (16, 8, 8) for k in range(6, 14)},
                **{k: (16, 16, 16) for k in range(14, 30)},
                30: (16, 32, 32)}

N_IMG_TOKENS = 257
N_TXT_TOKENS = 77


class NSDDataset(Dataset):
    """fMRI / image / caption triplets, as produced by the Brain-Diffuser preprocessing scripts."""

    def __init__(self, fmri_data, imgs_data, caption_data, transforms=None):
        self.fmri_data = np.load(fmri_data)
        self.imgs_data = np.load(imgs_data).astype(np.uint8)
        self.caption_data = np.load(caption_data, allow_pickle=True)
        self.transforms = transforms

    def __len__(self):
        return len(self.fmri_data)

    def __getitem__(self, idx):
        fmri = torch.tensor(self.fmri_data[idx])
        img = Image.fromarray(self.imgs_data[idx])
        if self.transforms:
            img = self.transforms(img)
        caption = self.caption_data[idx][0]  # first COCO caption
        return fmri, img, caption


def load_vdvae(vae_weights, vae_hyper, device):
    with open(vae_hyper, "rb") as fp:
        d = pickle.load(fp)
    H = Hyperparams()
    for k, v in d.items():
        H[k] = v
    vae = VAE(H)
    state_dict = torch.load(vae_weights, map_location="cpu")
    state_dict = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state_dict.items()}
    vae.load_state_dict(state_dict)
    return vae.to(device).eval()


class BrainDiffuserDecoder:
    """Fits the fMRI -> (VDVAE latents, CLIP-vision tokens, CLIP-text tokens) ridge models
    and saves everything `BrainDiffuserPretrainedDecoder` needs."""

    def __init__(self, vae_weights, vae_hyper, out_dir, device="cpu"):
        self.keep = 31
        self.device = device
        self.out_dir = out_dir
        self.shapes = VDVAE_SHAPES

        print("Loading pretrained backbones")
        self.vae = load_vdvae(vae_weights, vae_hyper, device)

        # Versatile Diffusion modified to accept CLIP embeddings instead of images / text
        self.pipe_embed = VersatileDiffusionDualGuidedFromCLIPEmbeddingPipeline.from_pretrained("shi-labs/versatile-diffusion")
        self.pipe_embed.remove_unused_weights()
        self.pipe_embed.to(self.device)

        # VDVAE ImageNet-64 input normalisation
        self.transform = torchvision.transforms.Compose([
            to_pil,
            torchvision.transforms.Resize(64),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=110 / 255, std=69 / 255),
        ])

    @torch.no_grad()
    def compute_features(self, dataloader):
        """Returns fmri, VDVAE latents (dict layer -> tensor), CLIP-vision tokens, CLIP-text tokens."""
        fmri, clip_img, clip_txt = [], [], []
        z = {k: [] for k in range(self.keep)}

        for x, y, c in tqdm.tqdm(dataloader):
            fmri.append(x)

            T = torch.stack([self.transform(i) for i in y])
            act = self.vae.encoder.forward(T.to(self.device))
            _, stats = self.vae.decoder.forward(act, get_latents=True)
            for k, s in enumerate(stats[:self.keep]):
                z[k].append(s["z"].cpu().clamp(-10, 10))

            clip_img.append(self.pipe_embed._encode_image_prompt(
                [to_pil(i) for i in y], device=self.device, num_images_per_prompt=1,
                do_classifier_free_guidance=False).cpu())
            clip_txt.append(self.pipe_embed._encode_text_prompt(
                list(c), device=self.device, num_images_per_prompt=1,
                do_classifier_free_guidance=False).cpu())

        fmri = torch.cat(fmri, 0)
        z = {k: torch.nan_to_num(torch.cat(v, 0)) for k, v in z.items()}
        return fmri, z, torch.cat(clip_img, 0), torch.cat(clip_txt, 0)

    def fit(self, train_dataloader, save=True):
        train_fmri, train_z, train_clip_img, train_clip_txt = self.compute_features(train_dataloader)

        # 1. z-score fMRI with train statistics
        self.train_fmri_mean = train_fmri.mean(0)
        self.train_fmri_std = train_fmri.std(0)
        X = torch.nan_to_num((train_fmri - self.train_fmri_mean) / self.train_fmri_std).numpy()

        # 2. ridge regressions
        print("Fit brain -> VDVAE latents")
        self.brain_to_latent = {}
        for k in tqdm.tqdm(range(self.keep)):
            m = Ridge(alpha=5e4, max_iter=10000, fit_intercept=True)
            m.fit(X, train_z[k].reshape(len(X), -1).numpy())
            self.brain_to_latent[k] = m

        print("Fit brain -> CLIP-vision tokens")
        self.brain_to_img_emb = []
        for i in tqdm.tqdm(range(N_IMG_TOKENS)):
            m = Ridge(alpha=6e4)
            m.fit(X, train_clip_img[:, i, :].numpy())
            self.brain_to_img_emb.append(m)

        print("Fit brain -> CLIP-text tokens")
        self.brain_to_txt_emb = []
        for i in tqdm.tqdm(range(N_TXT_TOKENS)):
            m = Ridge(alpha=1e5)
            m.fit(X, train_clip_txt[:, i, :].numpy())
            self.brain_to_txt_emb.append(m)

        # 3. statistics used to re-scale predictions at decoding time
        print("Computing adjust statistics")
        self.predicted_latent_stats = {}
        for k, m in self.brain_to_latent.items():
            zp = torch.tensor(m.predict(X)).reshape(-1, *self.shapes[k])
            self.predicted_latent_stats[k] = {"mean": zp.mean(0), "std": zp.std(0)}

        self.latent_adjust_values = {k: {"mean": train_z[k].mean(0), "std": train_z[k].std(0)} for k in range(self.keep)}

        img_pred = torch.stack([torch.tensor(m.predict(X)) for m in self.brain_to_img_emb], 1)
        txt_pred = torch.stack([torch.tensor(m.predict(X)) for m in self.brain_to_txt_emb], 1)
        self.predicted_img_emb_mean, self.predicted_img_emb_std = img_pred.mean(0), img_pred.std(0)
        self.predicted_txt_emb_mean, self.predicted_txt_emb_std = txt_pred.mean(0), txt_pred.std(0)

        self.clip_img_embeds_mean, self.clip_img_embeds_std = train_clip_img.mean(0), train_clip_img.std(0)
        self.clip_txt_embeds_mean, self.clip_txt_embeds_std = train_clip_txt.mean(0), train_clip_txt.std(0)

        if save:
            self.save()

    def save(self):
        out = self.out_dir
        os.makedirs(opj(out, "decoding"), exist_ok=True)

        torch.save(self.train_fmri_mean, opj(out, "train_fmri_mean.pt"))
        torch.save(self.train_fmri_std, opj(out, "train_fmri_std.pt"))

        with open(opj(out, "latent_adjust_values.sav"), "wb") as f:
            pickle.dump(self.latent_adjust_values, f)
        with open(opj(out, "predicted_latent_stats.sav"), "wb") as f:
            pickle.dump(self.predicted_latent_stats, f)

        torch.save(self.clip_img_embeds_mean, opj(out, "clip_img_embeds_mean.pt"))
        torch.save(self.clip_img_embeds_std, opj(out, "clip_img_embeds_std.pt"))
        torch.save(self.clip_txt_embeds_mean, opj(out, "clip_txt_embeds_mean.pt"))
        torch.save(self.clip_txt_embeds_std, opj(out, "clip_txt_embeds_std.pt"))

        torch.save(self.predicted_img_emb_mean, opj(out, "predicted_img_emb_mean.pt"))
        torch.save(self.predicted_img_emb_std, opj(out, "predicted_img_emb_std.pt"))
        torch.save(self.predicted_txt_emb_mean, opj(out, "predicted_txt_emb_mean.pt"))
        torch.save(self.predicted_txt_emb_std, opj(out, "predicted_txt_emb_std.pt"))

        for k, m in self.brain_to_latent.items():
            with open(opj(out, "decoding", f"brain_to_vdvae_latent_ridge_{k}.sav"), "wb") as f:
                pickle.dump(m, f)
        for i, m in enumerate(self.brain_to_img_emb):
            with open(opj(out, "decoding", f"brain_to_img_emb_ridge_{i}.sav"), "wb") as f:
                pickle.dump(m, f)
        for i, m in enumerate(self.brain_to_txt_emb):
            with open(opj(out, "decoding", f"brain_to_txt_emb_ridge_{i}.sav"), "wb") as f:
                pickle.dump(m, f)
        print(f"Saved decoder to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sub", type=int, required=True, help="NSD subject index, e.g. 1")
    p.add_argument("--data_dir", required=True, help="Brain-Diffuser processed_data/subjXX directory")
    p.add_argument("--vae_weights", required=True)
    p.add_argument("--vae_hyper", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    ds = NSDDataset(opj(a.data_dir, f"nsd_train_fmriavg_nsdgeneral_sub{a.sub}.npy"),
                    opj(a.data_dir, f"nsd_train_stim_sub{a.sub}.npy"),
                    opj(a.data_dir, f"nsd_train_cap_sub{a.sub}.npy"),
                    transforms=torchvision.transforms.ToTensor())
    dl = DataLoader(ds, a.batch_size, shuffle=False)

    BrainDiffuserDecoder(a.vae_weights, a.vae_hyper, a.out_dir, device=a.device).fit(dl)