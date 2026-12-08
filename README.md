# urban-cfd-cuda — GPU-Accelerated 3D/4D Urban Aerodynamics & HPC Tuning

A hands-on High-Performance Computing (HPC) systems engineering journey: taking a 3D atmospheric & urban aerodynamics workload from a **2-node Raspberry Pi 5 ARM64 Slurm cluster** (`~21 hours`) all the way to **Monash University's MASSIVE M3 GPU cluster (`NVIDIA L40S`)** (`~3 minutes` — **~400× speedup**), and scaling up to **56 million 3D voxels** across **15,212 real Melbourne buildings** with a 60 FPS WebGL 4D viewer.

![Melbourne 3D Urban Aerodynamics Overview](docs/images/01_melb_3d_aero_overview.png)

---

## Performance Tuning Journey (~400× Speedup)

All benchmarks below measure the exact same `100 × 100 × 50` (0.5M cells, 504 simulated hours) baseline workload before scaling up the domain:

| Stage | Hardware & Configuration | Time / Sim-Hour | 504-Hour Wall Time | Speedup vs. RPi 5 | Key Bottleneck & Fix |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Bare-Metal Edge Cluster** | 2× Raspberry Pi 5 (8 ARM64 cores, Open MPI) | ~150 s/hr | ~21 hrs | **1×** | `wlan0` dropouts under load → forced `--mca btl_tcp_if_include eth0` + atomic binary checkpointing |
| **2. M3 CPU Baseline** | Monash M3 `comp` (4 Intel MPI ranks, `-O3`) | 35.5 s/hr | ~5 hrs | **4.2×** | SSE2 fallback (no `-march=native`), missing `restrict` blocking SIMD, 100,800 MPI `Waitall`s/hr |
| **3. M3 CPU Tuned** | Monash M3 `comp` (4 ranks × 2 OMP threads = 8 cores) | 12.2 s/hr | ~100 mins | **12.3×** | Added C99 `restrict`, `-O3 -march=native -ffast-math`, batched 4-field `MPI_Waitall`, `I_MPI_PIN_DOMAIN=omp` |
| **4. M3 GPU (T4 FP64)** | Monash M3 `gpu` (1× NVIDIA Tesla T4, CUDA FP64) | 6.73 s/hr | ~56 mins | **22.3×** | Turing FP64 rate is 1/32 + 320 GB/s bandwidth ceiling (~1.5 TB/hr memory traffic) |
| **5. M3 GPU (L40S FP32)** | Monash M3 `gpu` (1× NVIDIA L40S, CUDA FP32) | **0.376 s/hr** | **189.95 s (~3.1 min)** | **~400×** | Entire 16 MB working set fits inside **L40S 96 MB L2 Cache** + 90.5 TFLOPS FP32 |

Once the baseline dropped from **21 hours → 3 minutes**, the freed compute budget unlocked much larger real-world domains on the L40S (`44.4 GB VRAM`):
- **Melbourne CBD Free Tram Zone (`260 × 200 × 60` @ 10m):** 3.12M cells, 672 hours (28 days), ~24 min wall time.
- **State-Wide Victoria Mesoscale (`410 × 290 × 30` @ 2km):** 3.57M cells across `820 × 580 km`, 20 real Open-Meteo stations + elevation, 672 hours in **~2 minutes**.
- **Greater Melbourne 3D/4D Urban Aerodynamics (`1000 × 800 × 70` @ 5m):** **56 million voxels** (`2.5 GB VRAM`) over **15,212 real OpenStreetMap buildings** (246 skyscrapers + 14,966 suburban houses).

---

## Visual Results

### 1. Melbourne CBD Skyscrapers & 3D Aerodynamic Streamlines (15,212 Buildings)
Close-up of Melbourne CBD towers rendered in Three.js (`1` merged `BufferGeometry` draw call for all 15,212 buildings) with interactive 3D streamlines advected through the M3 L40S GPU output (`int16`-quantized 4D binary, 28 frames across a 7-day forecast):

![Melbourne CBD 3D Streamlines](docs/images/02_melb_cbd_streamlines.png)

### 2. Victoria-Wide 2 km CUDA Mesoscale Map (Interactive Pan/Zoom)
Leaflet dark-mode pan/zoom map covering `820 × 580 km` of Victoria (`410 × 290 × 30`), with live Lat/Lon cursor probing, hourly frame interpolation, and toggleable thermal / rain-radar layers:

![Victoria 2km NWP Map](docs/images/03_victoria_2km_nwp.png)

---

## Key HPC & Systems Lessons Learned

### 1. Fault Tolerance & Network Binding (KarmCluster)
- **Problem:** Long-running multi-node MPI jobs on Raspberry Pi 5 crashed mid-run when `wlan0` dropped under sustained CPU/thermal load, and unshared local filesystems left stale state.
- **Fix:**
  - Forced Open MPI strictly onto gigabit Ethernet (`--mca btl_tcp_if_include eth0`).
  - Built an **atomic binary checkpoint/restart framework** (`fwrite` to `.tmp` → POSIX atomic `rename()` to `.bin.0`/`.bin.1`, keeping only the latest 2 sets to protect SD/NVMe space).
  - Learned that C `printf()` is block-buffered when redirected by Slurm; added explicit `fflush(stdout)` for real-time `tail -F` observability.

### 2. Slurm Operations & Cluster Governance (Monash M3)
- **Login Node Hygiene:** Never compile, download large datasets, or run heavy tooling on `m3-login1`/`m3-login2`. Every `mpicc` / `nvcc` build runs inside `sbatch` on the allocated compute node.
- **Backfill & FairShare Efficiency:** Requesting oversized `--time=` or multi-node allocations when nodes are `mix` causes long `(Priority)` queue delays. Tight `--time=` limits (e.g., `00:08:00`–`00:25:00`) backfill dramatically faster and protect group `FairShare` (`LevelFS`).
- **Scheduler Protection:** Never run tight `watch -n 1 squeue` loops against `slurmctld`. Use `tail -F` on job output files and post-run `sacct` / `jobstats`.
- **Quota Isolation:** Keep all builds, scripts, and compact exports inside `$HOME` (`20 GB` hard cap) and avoid writing raw uncompressed 3D grids every timestep.

### 3. CPU Vectorization & Hybrid MPI+OpenMP Tuning
- **Pointer Aliasing Killed SIMD:** Plain `double*` arrays prevented GCC `-O3` from auto-vectorizing inner stencil loops. Moving kernels into `static` functions with C99 `restrict` pointers + precomputing reciprocals (zero divisions in the inner loop) + `-march=native -ffast-math` unlocked AVX2/AVX-512 FMA.
- **Latency vs. Bandwidth:** Calling `MPI_Waitall` separately for 4 fields (`T, u, v, w`) meant 4× unnecessary synchronization overhead. Batching non-blocking `MPI_Isend`/`MPI_Irecv` into a single `MPI_Waitall` + binding Hybrid MPI+OpenMP with `I_MPI_PIN_DOMAIN=omp` cut runtime by **3×** on M3 CPUs.

### 4. GPU Architecture, Cache Residency & Numerical Guardrails
- **FP64 vs. FP32 & L2 Cache:** Moving from Tesla T4 (FP64, 320 GB/s) to NVIDIA L40S (FP32, 96 MB L2 cache, 864 GB/s) delivered an **18× GPU-to-GPU speedup** on the baseline grid because the entire 16 MB working set stayed L2-resident.
- **Kernel Launch Overhead & Warm-Starting:** Switching from 10 cold-start Jacobi iterations (`p = 0`) to 3–6 warm-start iterations and extracting 2D slices on-GPU (`416 KB` vs. `25 MB` PCIe transfer/hr) cut wall time by ~40%.
- **Fail-Fast Stability Checks:** Early runs silently blew up to `NaN` mid-job and kept burning GPU time. Adding strict 3D L1 CFL caps and an immediate `isfinite()` abort (`return 2;`) guaranteed zero wasted compute on diverged runs.

### 5. Compact 4D Binary Streaming & 60 FPS WebGL
- **2D Heightmap vs. 3D Voxel Mask:** Instead of shipping a 56 MB 3D solid mask to M3, rasterizing 15,212 OSM building polygons into a `1000 × 800` `uint16` heightmap took only **1.53 MB** (`35×` smaller) with identical 3D collision accuracy on GPU.
- **4D `int16` Quantization:** Packing 28 3D forecast frames (`125 × 100 × 24 × 4` channels) as `int16` (`0.01` precision) shrank a 134 MB float32 dump to **64.1 MB**, loading directly into Chrome via `ArrayBuffer` without any backend server.
- **WebGL Optimization:** Merging all 15,212 extruded buildings into a single `THREE.BufferGeometry` (1 draw call) and disabling `frustumCulled` on dynamic streamline buffers kept rendering locked at 60 FPS on a laptop RTX 5070.

---

## Repository Structure

```text
├── docs/images/                      # Screenshots captured from the local WebGL & Leaflet viewers
├── slurm/
│   ├── run_karm_mpi.slurm            # KarmCluster RPi5 (eth0 MPI binding)
│   ├── run_m3_hybrid.slurm           # Monash M3 CPU (Hybrid MPI+OpenMP + AVX)
│   └── run_m3_l40s_4d.slurm          # Monash M3 GPU (NVIDIA L40S CUDA)
├── src/
│   ├── mpi/
│   │   └── weather_block_3d_mpi.c    # C/MPI 3D solver with atomic checkpoint/restart
│   ├── cuda/
│   │   └── melb_aero_4d.cu           # 4D 7-Day Urban Aerodynamics CUDA engine (IBM + int16 export)
│   └── tools/
│       └── fetch_osm_buildings.py    # Overpass API fetcher + 5m heightmap rasterizer (15,212 buildings)
└── web/
    ├── melb_3d_aero_viewer.html      # Local 4D Three.js WebGL viewer (drag-and-drop .json + .bin)
    ├── victoria_weather_map.html     # Interactive pan/zoom Leaflet Victoria map
    └── weather_cbd_dashboard.html    # 2D Melbourne CBD Free Tram Zone telemetry dashboard
```

---

## Quick Start (Reproduce Pipeline)

1. **Fetch & Rasterize 15,212 Melbourne Buildings (Local):**
   ```bash
   python3 src/tools/fetch_osm_buildings.py
   # Produces melb_buildings.json (2.2 MB) and melb_heightmap.bin (1.5 MB)
   ```
2. **Run 4D Urban Aerodynamics on GPU Cluster (Slurm):**
   ```bash
   scp melb_heightmap.bin user@cluster:~/weather-block/
   sbatch slurm/run_m3_l40s_4d.slurm
   # Produces melb_aero_4d.bin (64 MB, 28 forecast frames)
   ```
3. **Inspect Locally in Browser (Zero Backend Required):**
   - Open `web/melb_3d_aero_viewer.html` in Chrome/Edge.
   - Load `melb_buildings.json` and `melb_aero_4d.bin`.
   - Use **Play 7d**, **Day Cards**, **Temp Slice Height**, **Wind Altitude**, and **Shift+Click** anywhere on the ground to release aerodynamic streamlines around buildings.

---

## Hardware Used
- **Edge Cluster:** 2× Raspberry Pi 5 (ARM64, 8 cores total, Slurm + Open MPI over Gigabit Ethernet)
- **HPC Cluster:** Monash eResearch MASSIVE M3 (`comp` Xeon/EPYC + `gpu` NVIDIA T4 / L40S 44.4 GB VRAM, Slurm + CUDA 12.2)
- **Local Visualization:** Lenovo Legion 5 (i7-13650HX, RTX 5070 Laptop, 32 GB RAM)

---

## AI Acknowledgement
AI coding assistants were used as a development pair for boilerplate CUDA/WebGL scaffolding, numerical stability debugging, and documentation drafting. System architecture decisions, cluster setup, Slurm job orchestration, performance profiling, and hardware validation on KarmCluster and Monash MASSIVE M3 were directed and executed by the author.

