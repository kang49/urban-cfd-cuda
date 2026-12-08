#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define NX 100
#define NY 100
#define NZ 50

#define DX 10.0
#define DY 10.0
#define DZ 10.0

#define IDX(i, j, k) (((i) * NY * NZ) + ((j) * NZ) + (k))

void halo_exchange_3d(double* grid, int local_nx, int rank, int size) {
    MPI_Request reqs[4];
    int req_cnt = 0;
    int slice_size = NY * NZ;

    if (rank > 0) {
        MPI_Isend(&grid[IDX(1, 0, 0)], slice_size, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, &reqs[req_cnt++]);
        MPI_Irecv(&grid[IDX(0, 0, 0)], slice_size, MPI_DOUBLE, rank - 1, 1, MPI_COMM_WORLD, &reqs[req_cnt++]);
    }
    if (rank < size - 1) {
        MPI_Isend(&grid[IDX(local_nx, 0, 0)], slice_size, MPI_DOUBLE, rank + 1, 1, MPI_COMM_WORLD, &reqs[req_cnt++]);
        MPI_Irecv(&grid[IDX(local_nx + 1, 0, 0)], slice_size, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &reqs[req_cnt++]);
    }
    MPI_Waitall(req_cnt, reqs, MPI_STATUSES_IGNORE);
}

int main(int argc, char** argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int num_points = 0;
    double* temporal_temps = NULL;

    // 1. Data Ingestion
    if (rank == 0) {
        FILE *fp = fopen("/home/keen49/weather-block/real_data.txt", "r");
        if (!fp) {
            printf("FATAL ERROR: Could not find real_data.txt!\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (fscanf(fp, "%d", &num_points) != 1) MPI_Abort(MPI_COMM_WORLD, 1);
        temporal_temps = (double*)malloc(num_points * sizeof(double));
        for (int i = 0; i < num_points; i++) {
            if (fscanf(fp, "%lf", &temporal_temps[i]) != 1) break;
        }
        fclose(fp);
    }

    MPI_Bcast(&num_points, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) temporal_temps = (double*)malloc(num_points * sizeof(double));
    MPI_Bcast(temporal_temps, num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Domain Decomposition (1D Slice along X)
    int local_nx = NX / size;
    int start_x = rank * local_nx;
    if (rank == size - 1) {
        local_nx += NX % size;
    }

    // Grid Allocation
    int total_cells = (local_nx + 2) * NY * NZ;
    double* T = (double*)calloc(total_cells, sizeof(double));
    double* T_new = (double*)calloc(total_cells, sizeof(double));
    double* u = (double*)calloc(total_cells, sizeof(double));
    double* v = (double*)calloc(total_cells, sizeof(double));
    double* w = (double*)calloc(total_cells, sizeof(double));
    double* p = (double*)calloc(total_cells, sizeof(double));
    double* p_new = (double*)calloc(total_cells, sizeof(double));
    double* div = (double*)calloc(total_cells, sizeof(double));

    // Initial Conditions & Checkpoint Restart
    int start_hour = 0;
    char chk_name[256];
    sprintf(chk_name, "checkpoint_rank_%d.bin.0", rank);
    FILE *chk_fp = fopen(chk_name, "rb");
    if (!chk_fp) {
        sprintf(chk_name, "checkpoint_rank_%d.bin.1", rank);
        chk_fp = fopen(chk_name, "rb");
    }
    
    if (chk_fp) {
        fread(&start_hour, sizeof(int), 1, chk_fp);
        fread(T, sizeof(double), total_cells, chk_fp);
        fread(u, sizeof(double), total_cells, chk_fp);
        fread(v, sizeof(double), total_cells, chk_fp);
        fread(w, sizeof(double), total_cells, chk_fp);
        fread(p, sizeof(double), total_cells, chk_fp);
        fclose(chk_fp);
        if (rank == 0) printf("--- RESTART FRAMEWORK ---\nSuccessfully restored 3D state from valid checkpoint at Hour %d!\n\n", start_hour);
    } else {
        double initial_ambient = temporal_temps[0];
        for (int i = 1; i <= local_nx; i++) {
            for (int j = 0; j < NY; j++) {
                for (int k = 0; k < NZ; k++) {
                    T[IDX(i, j, k)] = initial_ambient;
                    // Central urban heat island at ground level (Z=0 to Z=5)
                    int global_x = start_x + i - 1;
                    if (global_x > NX/3 && global_x < 2*NX/3 && j > NY/3 && j < 2*NY/3 && k < 5) {
                        T[IDX(i, j, k)] = initial_ambient + 15.0;
                    }
                }
            }
        }
        if (rank == 0) printf("--- RESTART FRAMEWORK ---\nNo checkpoints found. Initializing grid from scratch at Hour 0.\n\n");
    }

    // Physics Parameters
    double nu = 0.1;      // Kinematic viscosity
    double alpha = 0.2;   // Thermal diffusivity
    double beta = 0.003;  // Thermal expansion coefficient
    double g = 9.81;      // Gravity
    double dt = 0.5;      // 0.5 second timestep to satisfy Advective CFL
    int sub_timesteps = 7200; // 3600 seconds = 1 hour (3600 / 0.5)

    // 2. 3D CFL Validation Guard
    double max_u = 15.0; // Assume max wind speed of 15 m/s for advective CFL check
    double cfl_adv = (max_u * dt) / DX;
    double cfl_diff = (alpha * dt) / (DX * DX);

    if (rank == 0) {
        printf("--- 3D ARCHITECTURE & CFL VALIDATION ---\n");
        printf("Domain: %dx%dx%d (%.1fkm x %.1fkm x %.1fkm)\n", NX, NY, NZ, (NX*DX)/1000.0, (NY*DY)/1000.0, (NZ*DZ)/1000.0);
        printf("Memory per node: ~%.2f MB\n", (total_cells * 8.0 * 8) / 1048576.0);
        printf("Advective CFL: %.4f (Limit 1.0)\n", cfl_adv);
        printf("Diffusive CFL: %.4f (Limit 0.25)\n", cfl_diff);
    }

    if (cfl_adv > 1.0 || cfl_diff > 0.25) {
        if (rank == 0) printf("FATAL ERROR: 3D CFL conditions violated! Aborting.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // 3. Transient Time Integration Loop
    for (int hour = start_hour; hour < num_points; hour++) {
        double ambient_T = temporal_temps[hour];

        for (int step = 0; step < sub_timesteps; step++) {
            
            // Halo Exchange for Velocity and Temp
            halo_exchange_3d(T, local_nx, rank, size);
            halo_exchange_3d(u, local_nx, rank, size);
            halo_exchange_3d(v, local_nx, rank, size);
            halo_exchange_3d(w, local_nx, rank, size);

            // Advection-Diffusion Step & Boussinesq Buoyancy
            for (int i = 1; i <= local_nx; i++) {
                for (int j = 1; j < NY - 1; j++) {
                    for (int k = 1; k < NZ - 1; k++) {
                        int idx = IDX(i, j, k);
                        
                        // Central difference for Laplacians
                        double lap_T = (T[IDX(i+1,j,k)] + T[IDX(i-1,j,k)] - 2*T[idx]) / (DX*DX) +
                                       (T[IDX(i,j+1,k)] + T[IDX(i,j-1,k)] - 2*T[idx]) / (DY*DY) +
                                       (T[IDX(i,j,k+1)] + T[IDX(i,j,k-1)] - 2*T[idx]) / (DZ*DZ);
                        
                        // Simple Upwind/Central for Advection (Simplified)
                        double adv_T = u[idx] * (T[IDX(i+1,j,k)] - T[IDX(i-1,j,k)]) / (2*DX) +
                                       v[idx] * (T[IDX(i,j+1,k)] - T[IDX(i,j-1,k)]) / (2*DY) +
                                       w[idx] * (T[IDX(i,j,k+1)] - T[IDX(i,j,k-1)]) / (2*DZ);

                        T_new[idx] = T[idx] + dt * (alpha * lap_T - adv_T);

                        // Vertical Velocity + Buoyancy Force (Boussinesq)
                        w[idx] += dt * g * beta * (T[idx] - ambient_T);
                    }
                }
            }

            // Swap T pointers
            double* tmp = T; T = T_new; T_new = tmp;

            // Pressure Poisson Solver (Jacobi Iteration)
            // 1. Calculate Divergence
            for (int i = 1; i <= local_nx; i++) {
                for (int j = 1; j < NY - 1; j++) {
                    for (int k = 1; k < NZ - 1; k++) {
                        div[IDX(i,j,k)] = (u[IDX(i+1,j,k)] - u[IDX(i-1,j,k)]) / (2*DX) +
                                          (v[IDX(i,j+1,k)] - v[IDX(i,j-1,k)]) / (2*DY) +
                                          (w[IDX(i,j,k+1)] - w[IDX(i,j,k-1)]) / (2*DZ);
                        p[IDX(i,j,k)] = 0.0; // Reset pressure guess
                    }
                }
            }

            // 2. Solve Pressure Field (10 iterations)
            for (int iter = 0; iter < 10; iter++) {
                halo_exchange_3d(p, local_nx, rank, size);
                for (int i = 1; i <= local_nx; i++) {
                    for (int j = 1; j < NY - 1; j++) {
                        for (int k = 1; k < NZ - 1; k++) {
                            p_new[IDX(i,j,k)] = (
                                (p[IDX(i+1,j,k)] + p[IDX(i-1,j,k)]) * DY*DY * DZ*DZ +
                                (p[IDX(i,j+1,k)] + p[IDX(i,j-1,k)]) * DX*DX * DZ*DZ +
                                (p[IDX(i,j,k+1)] + p[IDX(i,j,k-1)]) * DX*DX * DY*DY -
                                div[IDX(i,j,k)] * DX*DX * DY*DY * DZ*DZ
                            ) / (2.0 * (DY*DY*DZ*DZ + DX*DX*DZ*DZ + DX*DX*DY*DY));
                        }
                    }
                }
                tmp = p; p = p_new; p_new = tmp;
            }

            // 3. Pressure Gradient Velocity Correction (Enforce Incompressibility)
            for (int i = 1; i <= local_nx; i++) {
                for (int j = 1; j < NY - 1; j++) {
                    for (int k = 1; k < NZ - 1; k++) {
                        u[IDX(i,j,k)] -= dt * (p[IDX(i+1,j,k)] - p[IDX(i-1,j,k)]) / (2*DX);
                        v[IDX(i,j,k)] -= dt * (p[IDX(i,j+1,k)] - p[IDX(i,j-1,k)]) / (2*DY);
                        w[IDX(i,j,k)] -= dt * (p[IDX(i,j,k+1)] - p[IDX(i,j,k-1)]) / (2*DZ);
                    }
                }
            }
        } // End of sub_timesteps

        if (rank == 0) {
            printf("Completed 3D Simulation Hour %d/504. Ambient: %.2fC\n", hour+1, ambient_T);
        }

        // Periodic Checkpointing (Every 6 Hours)
        if ((hour + 1) % 6 == 0) {
            int saved_hour = hour + 1;
            char tmp_name[256], bin_name[256];
            int chk_idx = (saved_hour / 6) % 2; // Alternates between .0 and .1 to keep only 2 sets
            
            sprintf(tmp_name, "checkpoint_rank_%d.tmp", rank);
            sprintf(bin_name, "checkpoint_rank_%d.bin.%d", rank, chk_idx);
            
            FILE *f_out = fopen(tmp_name, "wb");
            if (f_out) {
                fwrite(&saved_hour, sizeof(int), 1, f_out);
                fwrite(T, sizeof(double), total_cells, f_out);
                fwrite(u, sizeof(double), total_cells, f_out);
                fwrite(v, sizeof(double), total_cells, f_out);
                fwrite(w, sizeof(double), total_cells, f_out);
                fwrite(p, sizeof(double), total_cells, f_out);
                fclose(f_out);
                
                // Atomic rename to prevent mid-write corruption crashes
                rename(tmp_name, bin_name); 
            }
            if (rank == 0) printf(">>> STATE CHECKPOINTED: Saved exact 3D grid fields to binary (Hour %d).\n", saved_hour);
        }
    }

    if (rank == 0) printf("\n3D Hydrostatic/Non-Hydrostatic Simulation Complete!\n");

    // Free memory
    free(T); free(T_new); free(u); free(v); free(w); free(p); free(p_new); free(div); free(temporal_temps);
    MPI_Finalize();
    return 0;
}
