// The rates of guiding centres in the logical coordinates of a map, with B*_par.
//
// The C++ version (CPU); gc_mapped_rates_numpy.py next to this file documents the arguments.
// The arithmetic is double, the arrays are float32 or float64.

#include <cstdint>

#include "mpiparticles/kernels/guiding_centre_star.cuh"

template <typename S>
void gc_mapped_rates(
    S* e_field, const int64_t* /*e_field_shape*/,
    S* b_field, const int64_t* /*b_field_shape*/,
    S* grad_b, const int64_t* /*grad_b_shape*/,
    S* curl_unit_b, const int64_t* /*curl_unit_b_shape*/,
    S* inverse_jacobian, const int64_t* /*inverse_jacobian_shape*/,
    S* v_par, const int64_t* v_par_shape,
    S* mu, const int64_t* /*mu_shape*/,
    double charge, double mass,
    S* drift, const int64_t* drift_shape,
    S* accel, const int64_t* /*accel_shape*/,
    S* ratio, const int64_t* /*ratio_shape*/) {
    const int64_t markers = v_par_shape[0], ndim = drift_shape[0];
    const auto at = [markers](const S* rows, int64_t row, int64_t marker) {
        return (double)rows[row * markers + marker];
    };
#pragma omp parallel for schedule(static) if (markers >= 4096)
    for (int64_t i = 0; i < markers; ++i) {
        double dx, dy, dz, dv, star;
        mpiparticles_gc_star_rates<double>(
            at(e_field, 0, i), at(e_field, 1, i), at(e_field, 2, i),
            at(b_field, 0, i), at(b_field, 1, i), at(b_field, 2, i),
            at(grad_b, 0, i), at(grad_b, 1, i), at(grad_b, 2, i),
            at(curl_unit_b, 0, i), at(curl_unit_b, 1, i), at(curl_unit_b, 2, i),
            (double)v_par[i], (double)mu[i], charge, mass, dx, dy, dz, dv, star);
        for (int64_t axis = 0; axis < ndim; ++axis)
            drift[axis * markers + i] = (S)(
                at(inverse_jacobian, 3 * axis, i) * dx
                + at(inverse_jacobian, 3 * axis + 1, i) * dy
                + at(inverse_jacobian, 3 * axis + 2, i) * dz);
        accel[i] = (S)dv;
        ratio[i] = (S)star;
    }
}
