// The CUDA version (GPU) of the gc_mapped_rates kernel; gc_mapped_rates_numpy.py next to this
// file documents the arguments. One thread per marker.
//
// Templated on the element type Real of the arrays (float or double): a float32 store has no
// double operation.

#include "cunumpy/array_view.cuh"
#include "mpiparticles/kernels/guiding_centre_star.cuh"

template <typename Real>
__global__ void gc_mapped_rates(
    Array2D<Real> e_field,
    Array2D<Real> b_field,
    Array2D<Real> grad_b,
    Array2D<Real> curl_unit_b,
    Array3D<Real> inverse_jacobian,
    Array1D<Real> v_par,
    Array1D<Real> mu,
    double charge,
    double mass,
    Array2D<Real> drift,
    Array1D<Real> accel,
    Array1D<Real> ratio
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= v_par.shape[0]) return;
    Real dx, dy, dz, dv, star;
    mpiparticles_gc_star_rates<Real>(
        e_field(0, marker), e_field(1, marker), e_field(2, marker),
        b_field(0, marker), b_field(1, marker), b_field(2, marker),
        grad_b(0, marker), grad_b(1, marker), grad_b(2, marker),
        curl_unit_b(0, marker), curl_unit_b(1, marker), curl_unit_b(2, marker),
        v_par(marker), mu(marker), Real(charge), Real(mass), dx, dy, dz, dv, star);
    for (long long axis = 0; axis < drift.shape[0]; ++axis)
        drift(axis, marker) = inverse_jacobian(axis, 0, marker) * dx
                              + inverse_jacobian(axis, 1, marker) * dy
                              + inverse_jacobian(axis, 2, marker) * dz;
    accel(marker) = dv;
    ratio(marker) = star;
}
