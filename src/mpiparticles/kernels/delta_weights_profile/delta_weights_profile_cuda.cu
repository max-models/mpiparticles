// The CUDA version (GPU) of the delta_weights_profile kernel; delta_weights_profile_pyccel.py next
// to this file is the Pyccel version (CPU), with the same arguments. One thread per marker.
//
// Templated on the element type Real of the marker arrays (float or double); the exponent is
// computed in double in both, as on the CPU: it is a small difference of large logarithms.

#include "cunumpy/array_view.cuh"

template <typename Real>
__global__ void delta_weights_profile(
    Array1D<Real> weights,
    Array2D<Real> positions,
    Array2D<Real> velocities,
    Array1D<Real> log_f,
    Array1D<double> drift,
    Array1D<double> inverse_thermal,
    double log_peak,
    Array2D<double> cosines,
    Array2D<long long> layout,
    Array1D<Real> out
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= weights.shape[0]) return;
    const double weight = weights(marker);
    if (weight == 0.0) {  // a dead marker: no f either
        out(marker) = Real(0);
        return;
    }
    double density = 1.0, temperature = 1.0, total = 1.0;
    for (long long row = 0; row < cosines.shape[0]; ++row) {
        total += cosines(row, 0) *
                 cos(cosines(row, 1) * double(positions(layout(row, 0), marker)) + cosines(row, 2));
        if (layout(row, 2) == 1) {  // the last cosine of this axis
            if (layout(row, 1) == 0) density *= total;
            else temperature *= total;
            total = 1.0;
        }
    }
    double square = 0.0;
    for (long long component = 0; component < velocities.shape[0]; ++component) {
        const double scaled =
            (double(velocities(component, marker)) - drift(component)) * inverse_thermal(component);
        square += scaled * scaled;
    }
    const double exponent = log_peak + log(density) -
                            0.5 * double(velocities.shape[0]) * log(temperature) -
                            0.5 * square / temperature - double(log_f(marker));
    out(marker) = Real(-weight * expm1(exponent));
}
