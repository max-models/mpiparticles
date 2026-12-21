// The CUDA version (GPU) of the guiding_centre_velocity kernel;
// guiding_centre_velocity_pyccel.py next to this file is the Pyccel version (CPU), with the
// same arguments. One thread per marker.
//
// The velocities (3, N) to store after a guiding-centre step, in place: b_old and b_new
// (3, N) the field at the markers before and after it, v_par and mu (N,), the mass.
//
// Templated on the element type Real of the arrays (float or double), the instance chosen
// by the array dtypes at the call; the arithmetic is in Real, so a float32 store has no
// double operation (guiding_centre.cuh's float overloads).

#include "cunumpy/array_view.cuh"
#include "mpiparticles/kernels/guiding_centre.cuh"

template <typename Real>
__global__ void guiding_centre_velocity(
    Array2D<Real> velocities,
    Array2D<Real> b_old,
    Array2D<Real> b_new,
    Array1D<Real> v_par,
    Array1D<Real> mu,
    double mass
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= v_par.shape[0]) return;
    Real vx = velocities(0, marker), vy = velocities(1, marker), vz = velocities(2, marker);
    mpiparticles_gc_velocity(
        vx, vy, vz,
        b_old(0, marker), b_old(1, marker), b_old(2, marker),
        b_new(0, marker), b_new(1, marker), b_new(2, marker),
        v_par(marker), mu(marker), Real(mass));
    velocities(0, marker) = vx;
    velocities(1, marker) = vy;
    velocities(2, marker) = vz;
}
