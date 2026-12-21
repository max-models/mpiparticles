// The CUDA version (GPU) of the guiding_centre_rates kernel; guiding_centre_rates_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments. One thread per
// marker.
//
// dX/dt into drift (3, N) and dv_par/dt into accel (N,): the fields at the markers e_field,
// b_field, grad_b and curvature (3, N), v_par and mu (N,), the charge and the mass.
//
// Templated on the element type Real of the arrays (float or double), the instance chosen
// by the array dtypes at the call; the arithmetic is in Real, so a float32 store has no
// double operation (guiding_centre.cuh's float overloads).

#include "cunumpy/array_view.cuh"
#include "mpiparticles/kernels/guiding_centre.cuh"

template <typename Real>
__global__ void guiding_centre_rates(
    Array2D<Real> e_field,
    Array2D<Real> b_field,
    Array2D<Real> grad_b,
    Array2D<Real> curvature,
    Array1D<Real> v_par,
    Array1D<Real> mu,
    double charge,
    double mass,
    Array2D<Real> drift,
    Array1D<Real> accel
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= v_par.shape[0]) return;
    Real dx, dy, dz, dv;
    mpiparticles_gc_rates(
        e_field(0, marker), e_field(1, marker), e_field(2, marker),
        b_field(0, marker), b_field(1, marker), b_field(2, marker),
        grad_b(0, marker), grad_b(1, marker), grad_b(2, marker),
        curvature(0, marker), curvature(1, marker), curvature(2, marker),
        v_par(marker), mu(marker), Real(charge), Real(mass), dx, dy, dz, dv);
    drift(0, marker) = dx;
    drift(1, marker) = dy;
    drift(2, marker) = dz;
    accel(marker) = dv;
}
