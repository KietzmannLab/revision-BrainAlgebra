#!/bin/bash
#SBATCH --job-name=train_decoder
#SBATCH --output=revision_sbatch_output/decoder_%A_%a.log
#SBATCH --error=revision_sbatch_output/decoder_%A_%a.err
#SBATCH --partition=klab-gpu
#SBATCH -w klab-1
#SBATCH --time=48:00:00
#SBATCH --mem=300G
#SBATCH --array=3,5,6,7%1

SUB=${SLURM_ARRAY_TASK_ID}

python train_decoder.py --sub ${SUB} \
    --data_dir /share/klab/alkroner/brain-diffuser/data/processed_data/subj0${SUB} \
    --vae_weights /share/klab/alkroner/brain-diffuser/vdvae/model/imagenet64-iter-1600000-model-ema.th \
    --vae_hyper /home/student/j/jmihatsch/revision_diffuser/H.sav \
    --out_dir /share/klab/labstudents/jmihatsch/shared_unique_split/models/subj0${SUB} \
