/*
 * Melbourne 4D Urban Aerodynamics (7-Day Time-Varying CUDA Engine)
 * Grid: 500 x 400 x 48 (9.6M voxels @ 10m horizontal, 7.3m vertical)
 * Immersed Boundary Method (IBM) over 15,212 real OSM buildings (CBD + suburbs)
 * Exports int16-quantized 4D binary (28 frames x 2.4 MB = 64.1 MB) for 60 FPS WebGL.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define NX 500
#define NY 400
#define NZ 48

#define DX 10.0f
#define DY 10.0f
#define DZ 7.3f

#define IDX(i, j, k) (((size_t)(i) * NY * NZ) + ((size_t)(j) * NZ) + (size_t)(k))

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__ bool is_solid(const uint16_t * __restrict__ hmap, int i, int j, int k) {
    return ((float)k * DZ) < (float)hmap[i * NY + j];
}

__device__ __forceinline__ float wind_profile(float u_ref, int k) {
    float z = fmaxf(3.0f, (float)k * DZ);
    return u_ref * powf(z / 10.0f, 0.22f);
}

__global__ void k_init_4d(
    float * __restrict__ T, float * __restrict__ u, float * __restrict__ v, float * __restrict__ w,
    const uint16_t * __restrict__ hmap, float amb_T, float u_ref, float v_ref, float solar_dT
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= NX || j >= NY || k >= NZ) return;

    size_t idx = IDX(i, j, k);
    if (k == 0 || is_solid(hmap, i, j, k)) {
        u[idx] = 0.0f; v[idx] = 0.0f; w[idx] = 0.0f;
        T[idx] = amb_T + solar_dT;
    } else {
        u[idx] = fminf(12.0f, fmaxf(-12.0f, wind_profile(u_ref, k)));
        v[idx] = fminf(12.0f, fmaxf(-12.0f, wind_profile(v_ref, k)));
        w[idx] = 0.0f;
        T[idx] = amb_T - 0.0065f * (k * DZ);
    }
}

__global__ void k_apply_bc_4d(
    float * __restrict__ T, float * __restrict__ u, float * __restrict__ v, float * __restrict__ w,
    const uint16_t * __restrict__ hmap, float amb_T, float u_ref, float v_ref, float solar_dT
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= NX || j >= NY || k >= NZ) return;

    size_t idx = IDX(i, j, k);
    if (k == 0 || is_solid(hmap, i, j, k)) {
        u[idx] = 0.0f; v[idx] = 0.0f; w[idx] = 0.0f;
        T[idx] = amb_T + solar_dT;
        return;
    }

    int bcount = (i == 0 || i == NX - 1) + (j == 0 || j == NY - 1) + (k == NZ - 1);
    if (bcount == 0) return;

    float T_ref = amb_T - 0.0065f * (k * DZ);
    float ui = fminf(12.0f, fmaxf(-12.0f, wind_profile(u_ref, k)));
    float vi = fminf(12.0f, fmaxf(-12.0f, wind_profile(v_ref, k)));

    if (bcount >= 2 || k == NZ - 1) {
        u[idx] = ui; v[idx] = vi; w[idx] = 0.0f; T[idx] = T_ref;
        return;
    }
    if (i == 0) {
        if (u_ref >= 0.0f) { u[idx]=ui; v[idx]=vi; w[idx]=0.0f; T[idx]=T_ref; }
        else { size_t nb=IDX(1,j,k); u[idx]=u[nb]; v[idx]=v[nb]; w[idx]=w[nb]; T[idx]=T[nb]; }
    } else if (i == NX - 1) {
        if (u_ref <= 0.0f) { u[idx]=ui; v[idx]=vi; w[idx]=0.0f; T[idx]=T_ref; }
        else { size_t nb=IDX(NX-2,j,k); u[idx]=u[nb]; v[idx]=v[nb]; w[idx]=w[nb]; T[idx]=T[nb]; }
    } else if (j == 0) {
        if (v_ref >= 0.0f) { u[idx]=ui; v[idx]=vi; w[idx]=0.0f; T[idx]=T_ref; }
        else { size_t nb=IDX(i,1,k); u[idx]=u[nb]; v[idx]=v[nb]; w[idx]=w[nb]; T[idx]=T[nb]; }
    } else if (j == NY - 1) {
        if (v_ref <= 0.0f) { u[idx]=ui; v[idx]=vi; w[idx]=0.0f; T[idx]=T_ref; }
        else { size_t nb=IDX(i,NY-2,k); u[idx]=u[nb]; v[idx]=v[nb]; w[idx]=w[nb]; T[idx]=T[nb]; }
    }
}

__device__ __forceinline__ float adv_diff_up(
    const float * __restrict__ f, int i, int j, int k,
    float uc, float vc, float wc, float coeff,
    float inv_dx, float inv_dz, float inv_dx2, float inv_dz2
) {
    size_t idx = IDX(i, j, k);
    float fc = f[idx];
    float fxm = f[IDX(i-1,j,k)], fxp = f[IDX(i+1,j,k)];
    float fym = f[IDX(i,j-1,k)], fyp = f[IDX(i,j+1,k)];
    float fzm = f[IDX(i,j,k-1)], fzp = f[IDX(i,j,k+1)];

    float lap = (fxp + fxm + fyp + fym - 4.0f * fc) * inv_dx2 + (fzp + fzm - 2.0f * fc) * inv_dz2;
    float dfdx = (uc >= 0.0f) ? (fc - fxm) * inv_dx : (fxp - fc) * inv_dx;
    float dfdy = (vc >= 0.0f) ? (fc - fym) * inv_dx : (fyp - fc) * inv_dx;
    float dfdz = (wc >= 0.0f) ? (fc - fzm) * inv_dz : (fzp - fc) * inv_dz;
    return coeff * lap - (uc * dfdx + vc * dfdy + wc * dfdz);
}

__global__ void k_step_4d(
    const float * __restrict__ T, float * __restrict__ T_new,
    const float * __restrict__ u, float * __restrict__ u_new,
    const float * __restrict__ v, float * __restrict__ v_new,
    const float * __restrict__ w, float * __restrict__ w_new,
    const uint16_t * __restrict__ hmap,
    float dt, float nu, float dt_g_beta, float amb_T, float solar_dT,
    float inv_dx, float inv_dz, float inv_dx2, float inv_dz2
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < 1 || i >= NX - 1 || j < 1 || j >= NY - 1 || k < 1 || k >= NZ - 1) return;

    size_t idx = IDX(i, j, k);
    if (is_solid(hmap, i, j, k)) {
        u_new[idx] = 0.0f; v_new[idx] = 0.0f; w_new[idx] = 0.0f; T_new[idx] = amb_T + solar_dT;
        return;
    }

    float Tc = T[idx], uc = u[idx], vc = v[idx], wc = w[idx];
    float T_ref = amb_T - 0.0065f * (k * DZ);

    T_new[idx] = Tc + dt * adv_diff_up(T, i, j, k, uc, vc, wc, nu, inv_dx, inv_dz, inv_dx2, inv_dz2);
    u_new[idx] = uc + dt * adv_diff_up(u, i, j, k, uc, vc, wc, nu, inv_dx, inv_dz, inv_dx2, inv_dz2);
    v_new[idx] = vc + dt * adv_diff_up(v, i, j, k, uc, vc, wc, nu, inv_dx, inv_dz, inv_dx2, inv_dz2);
    w_new[idx] = wc + dt * adv_diff_up(w, i, j, k, uc, vc, wc, nu, inv_dx, inv_dz, inv_dx2, inv_dz2) + dt_g_beta * (Tc - T_ref);
}

__global__ void k_div_4d(
    const float * __restrict__ u, const float * __restrict__ v, const float * __restrict__ w,
    float * __restrict__ div, const uint16_t * __restrict__ hmap, float inv_2dx, float inv_2dz
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < 1 || i >= NX - 1 || j < 1 || j >= NY - 1 || k < 1 || k >= NZ - 1) return;
    size_t idx = IDX(i, j, k);
    if (is_solid(hmap, i, j, k)) { div[idx] = 0.0f; return; }
    div[idx] = (u[IDX(i+1,j,k)] - u[IDX(i-1,j,k)] + v[IDX(i,j+1,k)] - v[IDX(i,j-1,k)]) * inv_2dx +
               (w[IDX(i,j,k+1)] - w[IDX(i,j,k-1)]) * inv_2dz;
}

__global__ void k_jacobi_4d(
    const float * __restrict__ p, float * __restrict__ p_new,
    const float * __restrict__ div, const uint16_t * __restrict__ hmap,
    float cx, float cz, float cdiv
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < 1 || i >= NX - 1 || j < 1 || j >= NY - 1 || k < 1 || k >= NZ - 1) return;
    size_t idx = IDX(i, j, k);
    if (is_solid(hmap, i, j, k)) { p_new[idx] = 0.0f; return; }

    float pc = p[idx];
    float pxp = is_solid(hmap, i+1, j, k) ? pc : p[IDX(i+1,j,k)];
    float pxm = is_solid(hmap, i-1, j, k) ? pc : p[IDX(i-1,j,k)];
    float pyp = is_solid(hmap, i, j+1, k) ? pc : p[IDX(i,j+1,k)];
    float pym = is_solid(hmap, i, j-1, k) ? pc : p[IDX(i,j-1,k)];
    float pzp = is_solid(hmap, i, j, k+1) ? pc : p[IDX(i,j,k+1)];
    float pzm = (k == 1 || is_solid(hmap, i, j, k-1)) ? pc : p[IDX(i,j,k-1)];

    p_new[idx] = (pxp + pxm + pyp + pym) * cx + (pzp + pzm) * cz - div[idx] * cdiv;
}

__global__ void k_corr_4d(
    float * __restrict__ u, float * __restrict__ v, float * __restrict__ w,
    const float * __restrict__ p, const uint16_t * __restrict__ hmap, float inv_2dx, float inv_2dz
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < 1 || i >= NX - 1 || j < 1 || j >= NY - 1 || k < 1 || k >= NZ - 1) return;
    size_t idx = IDX(i, j, k);
    if (is_solid(hmap, i, j, k)) { u[idx]=0.0f; v[idx]=0.0f; w[idx]=0.0f; return; }

    float pc = p[idx];
    float pxp = is_solid(hmap, i+1, j, k) ? pc : p[IDX(i+1,j,k)];
    float pxm = is_solid(hmap, i-1, j, k) ? pc : p[IDX(i-1,j,k)];
    float pyp = is_solid(hmap, i, j+1, k) ? pc : p[IDX(i,j+1,k)];
    float pym = is_solid(hmap, i, j-1, k) ? pc : p[IDX(i,j-1,k)];
    float pzp = is_solid(hmap, i, j, k+1) ? pc : p[IDX(i,j,k+1)];
    float pzm = (k == 1 || is_solid(hmap, i, j, k-1)) ? pc : p[IDX(i,j,k-1)];

    float un = u[idx] - (pxp - pxm) * inv_2dx;
    float vn = v[idx] - (pyp - pym) * inv_2dx;
    float wn = w[idx] - (pzp - pzm) * inv_2dz;

    float l1 = fabsf(un) + fabsf(vn) + fabsf(wn);
    if (l1 > 16.0f) { float s = 16.0f / l1; un *= s; vn *= s; wn *= s; }
    u[idx] = un; v[idx] = vn; w[idx] = wn;
}

__global__ void k_quantize_export(
    const float * __restrict__ u, const float * __restrict__ v,
    const float * __restrict__ w, const float * __restrict__ T,
    int16_t * __restrict__ ou, int16_t * __restrict__ ov,
    int16_t * __restrict__ ow, int16_t * __restrict__ oT,
    int onx, int ony, int onz
) {
    int ok = blockIdx.x * blockDim.x + threadIdx.x;
    int oj = blockIdx.y * blockDim.y + threadIdx.y;
    int oi = blockIdx.z * blockDim.z + threadIdx.z;
    if (oi >= onx || oj >= ony || ok >= onz) return;

    int i = min(NX - 1, oi * 4 + 2), j = min(NY - 1, oj * 4 + 2), k = min(NZ - 1, ok * 2 + 1);
    size_t src = IDX(i, j, k);
    size_t dst = ((size_t)oi * ony + oj) * onz + ok;
    ou[dst] = (int16_t)fminf(32000.0f, fmaxf(-32000.0f, u[src] * 100.0f));
    ov[dst] = (int16_t)fminf(32000.0f, fmaxf(-32000.0f, v[src] * 100.0f));
    ow[dst] = (int16_t)fminf(32000.0f, fmaxf(-32000.0f, w[src] * 100.0f));
    oT[dst] = (int16_t)fminf(32000.0f, fmaxf(-32000.0f, T[src] * 100.0f));
}

static double wall_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main() {
    double t0 = wall_time();
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    uint16_t *raw_hmap = (uint16_t*)malloc(1000 * 800 * sizeof(uint16_t));
    FILE *fp = fopen("melb_heightmap.bin", "rb");
    if (!fp) { fprintf(stderr, "FATAL: melb_heightmap.bin not found!\n"); return 1; }
    fread(raw_hmap, sizeof(uint16_t), 1000 * 800, fp);
    fclose(fp);

    uint16_t *h_hmap = (uint16_t*)calloc(NX * NY, sizeof(uint16_t));
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NY; j++) {
            uint16_t m = 0;
            for (int di = 0; di < 2; di++)
                for (int dj = 0; dj < 2; dj++) {
                    uint16_t v = raw_hmap[(i*2 + di) * 800 + (j*2 + dj)];
                    if (v > m) m = v;
                }
            h_hmap[i * NY + j] = m;
        }
    }
    free(raw_hmap);

    fp = fopen("real_data_multi.txt", "r");
    if (!fp) { fprintf(stderr, "FATAL: real_data_multi.txt not found!\n"); return 1; }
    int num_pts = 0; fscanf(fp, "%d", &num_pts);
    char (*all_ts)[32] = (char(*)[32])malloc(num_pts * 32);
    float *all_T = (float*)malloc(num_pts * sizeof(float));
    float *all_u = (float*)malloc(num_pts * sizeof(float));
    float *all_v = (float*)malloc(num_pts * sizeof(float));
    float *all_rad = (float*)malloc(num_pts * sizeof(float));
    float *all_rh = (float*)malloc(num_pts * sizeof(float));
    int *all_fcst = (int*)malloc(num_pts * sizeof(int));
    for (int i = 0; i < num_pts; i++) {
        fscanf(fp, "%31s %f %f %f %f %f %d", all_ts[i], &all_T[i], &all_u[i], &all_v[i], &all_rad[i], &all_rh[i], &all_fcst[i]);
    }
    fclose(fp);

    int f_idxs[64], nframes = 0, fcst_start = 0;
    for (int i = 0; i < num_pts; i++) if (all_fcst[i]) { fcst_start = i; break; }
    for (int i = fcst_start; i < num_pts && nframes < 28; i += 6) f_idxs[nframes++] = i;

    const size_t total = (size_t)NX * NY * NZ;
    const size_t bytes = total * sizeof(float);
    uint16_t *d_hmap;
    float *d_T, *d_T_new, *d_u, *d_u_new, *d_v, *d_v_new, *d_w, *d_w_new, *d_p, *d_p_new, *d_div;
    CUDA_CHECK(cudaMalloc(&d_hmap, NX * NY * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_hmap, h_hmap, NX * NY * sizeof(uint16_t), cudaMemcpyHostToDevice));
    free(h_hmap);

    CUDA_CHECK(cudaMalloc(&d_T, bytes));  CUDA_CHECK(cudaMalloc(&d_T_new, bytes));
    CUDA_CHECK(cudaMalloc(&d_u, bytes));  CUDA_CHECK(cudaMalloc(&d_u_new, bytes));
    CUDA_CHECK(cudaMalloc(&d_v, bytes));  CUDA_CHECK(cudaMalloc(&d_v_new, bytes));
    CUDA_CHECK(cudaMalloc(&d_w, bytes));  CUDA_CHECK(cudaMalloc(&d_w_new, bytes));
    CUDA_CHECK(cudaMalloc(&d_p, bytes));  CUDA_CHECK(cudaMalloc(&d_p_new, bytes));
    CUDA_CHECK(cudaMalloc(&d_div, bytes));
    CUDA_CHECK(cudaMemset(d_p, 0, bytes)); CUDA_CHECK(cudaMemset(d_p_new, 0, bytes));
    CUDA_CHECK(cudaMemset(d_div, 0, bytes));

    const int onx = NX / 4, ony = NY / 4, onz = NZ / 2;
    const size_t on = (size_t)onx * ony * onz;
    int16_t *du, *dv, *dw, *dTo;
    CUDA_CHECK(cudaMalloc(&du, on*2)); CUDA_CHECK(cudaMalloc(&dv, on*2));
    CUDA_CHECK(cudaMalloc(&dw, on*2)); CUDA_CHECK(cudaMalloc(&dTo, on*2));
    int16_t *hu = (int16_t*)malloc(on*2), *hv = (int16_t*)malloc(on*2);
    int16_t *hw = (int16_t*)malloc(on*2), *hTo = (int16_t*)malloc(on*2);

    FILE *out = fopen("melb_aero_4d.bin", "wb");
    int32_t hdr[5] = {0x34444145, nframes, onx, ony, onz};
    fwrite(hdr, sizeof(int32_t), 5, out);

    dim3 block(32, 4, 2);
    dim3 grid((NZ+block.x-1)/block.x, (NY+block.y-1)/block.y, (NX+block.z-1)/block.z);
    dim3 ob(8, 8, 4);
    dim3 og((onz+ob.x-1)/ob.x, (ony+ob.y-1)/ob.y, (onx+ob.z-1)/ob.z);

    const float dt = 0.35f, nu = 2.0f, dt_g_beta = dt * 9.81f * 0.003f;
    const float inv_dx = 1.0f/DX, inv_dz = 1.0f/DZ, inv_2dx = 1.0f/(2.0f*DX), inv_2dz = 1.0f/(2.0f*DZ);
    const float inv_dx2 = 1.0f/(DX*DX), inv_dz2 = 1.0f/(DZ*DZ);
    const float dx2 = DX*DX, dz2 = DZ*DZ;
    const float denom = 2.0f * (2.0f * dx2 * dz2 + dx2 * dx2);
    const float cx = (dx2 * dz2) / denom, cz = (dx2 * dx2) / denom, cdiv = (dx2 * dx2 * dz2) / denom;

    for (int f = 0; f < nframes; f++) {
        int idx = f_idxs[f];
        float amb = all_T[idx];
        float uref = fminf(10.0f, fmaxf(-10.0f, all_u[idx]));
        float vref = fminf(10.0f, fmaxf(-10.0f, all_v[idx]));
        float rad = all_rad[idx], rh = all_rh[idx];
        float solar_dT = (rad / 1000.0f) * 9.0f;

        k_init_4d<<<grid, block>>>(d_T, d_u, d_v, d_w, d_hmap, amb, uref, vref, solar_dT);
        CUDA_CHECK(cudaMemcpy(d_T_new, d_T, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_new, d_u, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_new, d_v, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_new, d_w, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_p, 0, bytes));

        for (int step = 0; step < 300; step++) {
            k_step_4d<<<grid, block>>>(d_T, d_T_new, d_u, d_u_new, d_v, d_v_new, d_w, d_w_new,
                                       d_hmap, dt, nu, dt_g_beta, amb, solar_dT, inv_dx, inv_dz, inv_dx2, inv_dz2);
            float *tmp;
            tmp=d_T; d_T=d_T_new; d_T_new=tmp;
            tmp=d_u; d_u=d_u_new; d_u_new=tmp;
            tmp=d_v; d_v=d_v_new; d_v_new=tmp;
            tmp=d_w; d_w=d_w_new; d_w_new=tmp;

            k_apply_bc_4d<<<grid, block>>>(d_T, d_u, d_v, d_w, d_hmap, amb, uref, vref, solar_dT);
            k_div_4d<<<grid, block>>>(d_u, d_v, d_w, d_div, d_hmap, inv_2dx, inv_2dz);
            for (int it = 0; it < 6; it++) {
                k_jacobi_4d<<<grid, block>>>(d_p, d_p_new, d_div, d_hmap, cx, cz, cdiv);
                tmp=d_p; d_p=d_p_new; d_p_new=tmp;
            }
            k_corr_4d<<<grid, block>>>(d_u, d_v, d_w, d_p, d_hmap, inv_2dx, inv_2dz);
        }

        k_quantize_export<<<og, ob>>>(d_u, d_v, d_w, d_T, du, dv, dw, dTo, onx, ony, onz);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hu, du, on*2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv, dv, on*2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hw, dw, on*2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hTo, dTo, on*2, cudaMemcpyDeviceToHost));

        char ts_buf[20]; memset(ts_buf, 0, 20); strncpy(ts_buf, all_ts[idx], 19);
        float meta[5] = {amb, rad, rh, uref, vref};
        fwrite(ts_buf, 1, 20, out);
        fwrite(meta, sizeof(float), 5, out);
        fwrite(hu, sizeof(int16_t), on, out);
        fwrite(hv, sizeof(int16_t), on, out);
        fwrite(hw, sizeof(int16_t), on, out);
        fwrite(hTo, sizeof(int16_t), on, out);
    }

    fclose(out);
    printf("COMPLETE! Exported 4D 7-Day melb_aero_4d.bin (%.1f MB) in %.1fs\n",
           (20.0 + nframes * (40.0 + on * 8.0)) / 1048576.0, wall_time() - t0);
    return 0;
}
