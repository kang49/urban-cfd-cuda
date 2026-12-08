#!/bin/bash
#SBATCH --account=vf38
#SBATCH --job-name=melb_4d_l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=aero_4d_%j.out
#SBATCH --error=aero_4d_%j.err

module load cuda/12.2.0
nvcc -O3 -use_fast_math -arch=sm_89 ../src/cuda/melb_aero_4d.cu -o melb_aero_4d
./melb_aero_4d
