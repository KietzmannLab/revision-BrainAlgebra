#!/bin/bash
#SBATCH --job-name=BrainAlgebra
#SBATCH --output=revision_sbatch_output/BrainAlgebra_%A_%a.log
#SBATCH --error=revision_sbatch_output/BrainAlgebra_%A_%a.err
#SBATCH --partition=klab-gpu
#SBATCH --gres=gpu:1
#SBATCH -w klab-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=300G
#SBATCH --time=48:00:00
#SBATCH --array=1

python revision_brain_algebra.py ${SLURM_ARRAY_TASK_ID}