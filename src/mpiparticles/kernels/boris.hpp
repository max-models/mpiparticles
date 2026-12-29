// The Boris velocity update for the C++ kernels of any package:
//
//     #include "mpiparticles/kernels/boris.hpp"
//
// with include_dirs=xp.kernels.source_roots("mpiparticles"). They are the functions of boris.cuh
// (mpiparticles_boris, mpiparticles_relativistic_boris, mpiparticles_lorentz_factor, each for
// double and float), compiled as C++: one definition for both.
//
// They have no branch, so that a loop over markers vectorises. In GCC the root in the
// relativistic one vectorises only under
//
//     #pragma GCC optimize("no-math-errno")
//
// Such a pragma goes before the include: a function with other options than its caller is not
// inlined.

#ifndef MPIPARTICLES_KERNELS_BORIS_HPP
#define MPIPARTICLES_KERNELS_BORIS_HPP

#include <cmath>

// a C++ compiler has no device functions
#ifndef __device__
#define __device__
#endif
using std::sqrt;
#include "mpiparticles/kernels/boris.cuh"

#endif  // MPIPARTICLES_KERNELS_BORIS_HPP
