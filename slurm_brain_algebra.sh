#!/bin/bash
#SBATCH --job-name=BrainAlgebra
#SBATCH --output=revision_sbatch_output/BrainAlgebra_%A_%a.log
#SBATCH --error=revision_sbatch_output/BrainAlgebra_%A_%a.err
#SBATCH --partition=klab-gpu
#SBATCH --exclude=klab-7,klab-8
#SBATCH --time=48:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-29%2

python revision_brain_algebra.py ${SLURM_ARRAY_TASK_ID}