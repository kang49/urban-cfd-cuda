#!/bin/bash
#SBATCH --job-name=weather_3d_karm
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --time=24:00:00
#SBATCH --output=weather_3d_%j.out
#SBATCH --error=weather_3d_%j.err

# KarmCluster (2x Raspberry Pi 5 ARM64):
# Force MPI over gigabit eth0 — wlan0 drops under heavy CPU load / thermal stress.
mpirun --bind-to none --mca btl_tcp_if_include eth0 -np 8 ./weather_block_3d_mpi
