// The Boris velocity update as a device function, and its relativistic version, for the CUDA
// kernels of mpiparticles and of the codes that fuse them into their own pushes:
//
//     #include "mpiparticles/kernels/boris.cuh"
//
// with include_dirs=xp.kernels.source_roots("mpiparticles"). boris.py next to this file has
// the NumPy version (mpiparticles.kernels.boris.boris_update) and boris_pyccel.py the Pyccel one.
//
// Each function has a double and a float overload. The float ones are the same arithmetic in
// float, with float literals and sqrtf, for the float32 instances of templated kernels: no
// double operation is left (float64 arithmetic is 1/32 to 1/64 of float32 on consumer GPUs).
// A call mixing float and double arguments is ambiguous between the two overloads, so a
// silent promotion does not compile.

#pragma once

// The velocity (vx, vy, vz) after one Boris step, in place: the half kick (kx, ky, kz),
// q/m E dt/2, the rotation about t = q/m B dt/2 and the second half kick.
// Computed in local values and stored once: a C++ caller may pass elements of arrays, where GCC
// keeps every store in between (up to 16 % of a push).
__device__ inline void mpiparticles_boris(double& vx, double& vy, double& vz,
                                          double kx, double ky, double kz,
                                          double tx, double ty, double tz) {
    const double mx = vx + kx, my = vy + ky, mz = vz + kz;
    const double factor = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz);
    const double sx = factor * tx, sy = factor * ty, sz = factor * tz;
    const double px = mx + my * tz - mz * ty;
    const double py = my + mz * tx - mx * tz;
    const double pz = mz + mx * ty - my * tx;
    vx = mx + (py * sz - pz * sy) + kx;
    vy = my + (pz * sx - px * sz) + ky;
    vz = mz + (px * sy - py * sx) + kz;
}

// The Lorentz factor gamma = sqrt(1 + |u|^2 / c^2) of the proper velocity u = gamma v;
// inv_c2 is 1 / c^2.
__device__ inline double mpiparticles_lorentz_factor(double ux, double uy, double uz,
                                                     double inv_c2) {
    return sqrt(1.0 + (ux * ux + uy * uy + uz * uz) * inv_c2);
}

// The proper velocity (ux, uy, uz) = gamma v after one relativistic Boris step, in place:
// the half kick (kx, ky, kz), q/m E dt/2, the rotation about t = q/m B dt/(2 gamma) with
// gamma that of u + k, and the second half kick. (bx, by, bz) is q/m B dt/2, inv_c2 is 1/c^2.
__device__ inline void mpiparticles_relativistic_boris(double& ux, double& uy, double& uz,
                                                       double kx, double ky, double kz,
                                                       double bx, double by, double bz,
                                                       double inv_c2) {
    const double inv_gamma =
        1.0 / mpiparticles_lorentz_factor(ux + kx, uy + ky, uz + kz, inv_c2);
    mpiparticles_boris(ux, uy, uz, kx, ky, kz, bx * inv_gamma, by * inv_gamma,
                       bz * inv_gamma);
}

__device__ inline void mpiparticles_boris(float& vx, float& vy, float& vz, float kx,
                                          float ky, float kz, float tx, float ty,
                                          float tz) {
    const float mx = vx + kx, my = vy + ky, mz = vz + kz;
    const float factor = 2.0f / (1.0f + tx * tx + ty * ty + tz * tz);
    const float sx = factor * tx, sy = factor * ty, sz = factor * tz;
    const float px = mx + my * tz - mz * ty;
    const float py = my + mz * tx - mx * tz;
    const float pz = mz + mx * ty - my * tx;
    vx = mx + (py * sz - pz * sy) + kx;
    vy = my + (pz * sx - px * sz) + ky;
    vz = mz + (px * sy - py * sx) + kz;
}

__device__ inline float mpiparticles_lorentz_factor(float ux, float uy, float uz,
                                                    float inv_c2) {
    return sqrtf(1.0f + (ux * ux + uy * uy + uz * uz) * inv_c2);
}

__device__ inline void mpiparticles_relativistic_boris(float& ux, float& uy, float& uz,
                                                       float kx, float ky, float kz,
                                                       float bx, float by, float bz,
                                                       float inv_c2) {
    const float inv_gamma =
        1.0f / mpiparticles_lorentz_factor(ux + kx, uy + ky, uz + kz, inv_c2);
    mpiparticles_boris(ux, uy, uz, kx, ky, kz, bx * inv_gamma, by * inv_gamma,
                       bz * inv_gamma);
}
