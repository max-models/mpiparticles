// The CUDA version (GPU) of the delta_weights kernel; delta_weights_pyccel.py next to this
// file is the Pyccel version (CPU), with the same arguments. One thread per marker.
//
// Templated on the element type Real of the marker arrays (float or double); the exponent is
// computed in double in both, as on the CPU: it is a small difference of large logarithms.

#include "cunumpy/array_view.cuh"

template <typename Real>
__global__ void delta_weights(
    Array1D<Real> weights,
    Array2D<Real> velocities,
    Array1D<Real> log_f,
    Array1D<double> drift,
    Array1D<double> inverse_thermal,
    double log_peak,
    Array1D<Real> out
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= weights.shape[0]) return;
    const double weight = weights(marker);
    if (weight == 0.0) {  // a dead marker: no f either
        out(marker) = Real(0);
        return;
    }
    double square = 0.0;
    for (long long component = 0; component < velocities.shape[0]; ++component) {
        const double scaled =
            (double(velocities(component, marker)) - drift(component)) * inverse_thermal(component);
        square += scaled * scaled;
    }
    out(marker) = Real(-weight * expm1(log_peak - 0.5 * square - double(log_f(marker))));
}
