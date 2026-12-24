// Reorder all marker columns in place by one permutation.
//
// C++ host version of sort_rows_pyccel.py: each row is gathered into one scratch
// row (all columns stay in the same call), through plain pointers and on the
// OpenMP threads. Column i becomes column order[i]; columns at or after
// len(order) are untouched, as is order.

#include <cstdint>
#include <vector>

namespace {

template <typename T>
void reorder_row(T* row, const int64_t* order, int64_t count, T* scratch) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < count; ++i) scratch[i] = row[order[i]];
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < count; ++i) row[i] = scratch[i];
}

}  // namespace

template <typename S>
void sort_rows(
    S* positions, const int64_t* positions_shape,
    S* velocities, const int64_t* velocities_shape,
    S* weights, const int64_t* weights_shape,
    int64_t* ids, const int64_t* ids_shape,
    S* extra, const int64_t* extra_shape,
    int64_t* order, const int64_t* order_shape) {
    (void)weights_shape;
    const int64_t count = order_shape[0];
    if (count <= 0) return;
    const int64_t ndim = positions_shape[0];
    const int64_t capacity = positions_shape[1];
    const int64_t nvel = velocities_shape[0];
    static thread_local std::vector<int64_t> storage;
    if ((int64_t)storage.size() < count) storage.resize((size_t)count);
    S* scratch = reinterpret_cast<S*>(storage.data());
    for (int64_t dim = 0; dim < ndim; ++dim)
        reorder_row<S>(positions + dim * capacity, order, count, scratch);
    for (int64_t dim = 0; dim < nvel; ++dim)
        reorder_row<S>(velocities + dim * capacity, order, count, scratch);
    reorder_row<S>(weights, order, count, scratch);
    if (ids_shape[0] == capacity)
        reorder_row<int64_t>(ids, order, count, storage.data());
    if (extra_shape[1] == capacity)
        for (int64_t row = 0; row < extra_shape[0]; ++row)
            reorder_row<S>(extra + row * capacity, order, count, scratch);
}
