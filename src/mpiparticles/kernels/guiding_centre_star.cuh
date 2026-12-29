// The guiding-centre rates with B*_par, one source for the CUDA and the C++ kernels:
//
//     #include "mpiparticles/kernels/guiding_centre_star.cuh"
//
// with include_dirs=xp.kernels.source_roots("mpiparticles"). guiding_centre.py next to this
// file has the NumPy version, `guiding_centre_star_rates`, with the same arithmetic.
//
// Real is float or double: a float instance has no double operation.

#pragma once

#ifndef __CUDACC_RTC__  // NVRTC has no math.h: the functions are built in
#include <math.h>
#endif

// a C++ compiler has no device functions
#if !defined(__device__) && !defined(__CUDACC__) && !defined(__CUDACC_RTC__)
#define __device__
#endif

// dX/dt (dx, dy, dz) and dv_par/dt (dv) of a guiding centre with B* = B + (m v_par / q) curl b,
// from E, B, the gradient (g) of |B| and the curl (c) of b = B / |B|; and B*_par / |B| (ratio).
template <typename Real>
__device__ inline void mpiparticles_gc_star_rates(
    Real ex, Real ey, Real ez,
    Real bx, Real by, Real bz,
    Real gx, Real gy, Real gz,
    Real cx, Real cy, Real cz,
    Real v_par, Real mu, Real charge, Real mass,
    Real& dx, Real& dy, Real& dz, Real& dv, Real& ratio) {
    const Real magnitude = sqrt(bx * bx + by * by + bz * bz);
    const Real ux = bx / magnitude, uy = by / magnitude, uz = bz / magnitude;
    const Real length = (mass / charge) * v_par / magnitude;  // the signed m v_par / (q B)
    const Real sx = ux + length * cx, sy = uy + length * cy, sz = uz + length * cz;
    ratio = ux * sx + uy * sy + uz * sz;
    const Real moment = mu / charge;  // the force over the charge: (mu / q) grad B - E
    const Real fx = moment * gx - ex, fy = moment * gy - ey, fz = moment * gz - ez;
    dx = (v_par * sx + (uy * fz - uz * fy) / magnitude) / ratio;
    dy = (v_par * sy + (uz * fx - ux * fz) / magnitude) / ratio;
    dz = (v_par * sz + (ux * fy - uy * fx) / magnitude) / ratio;
    dv = -(charge / mass) * (sx * fx + sy * fy + sz * fz) / ratio;
}
