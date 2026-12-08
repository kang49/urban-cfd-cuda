#!/bin/bash
#SBATCH --account=vf38
#SBATCH --job-name=weather_3d_hybrid
#SBATCH --partition=comp
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=weather_3d_%j.out
#SBATCH --error=weather_3d_%j.err

# M3 HPC Governance: Always compile on compute node, never on login nodes.
module load intel-mpi/2019.10.317-linux-centos7-skylake_avx512-gcc11.2.0
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export I_MPI_PIN_DOMAIN=omp

mpicc -O3 -march=native -ffast-math -fopenmp -std=c99 \
  ../src/mpi/weather_block_3d_hybrid.c -o weather_block_3d_hybrid -lm
mpirun -np $SLURM_NTASKS ./weather_block_3d_hybrid
