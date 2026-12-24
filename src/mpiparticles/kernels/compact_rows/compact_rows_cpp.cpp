// Stable in-place compaction of the alive columns of start:stop.
//
// C++ host version of compact_rows_pyccel.py: one pass over alive finds the dead
// rows, then each field row moves its alive runs with memmove. A range without a
// dead row returns after the alive count, touching no field data.

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

template <typename T>
void move_runs(T* row, int64_t start, int64_t stop,
               const std::vector<int64_t>& dead, int64_t* write) {
    int64_t from = start;
    for (const int64_t hole : dead) {
        if (hole > from) {
            const int64_t count = hole - from;
            if (*write != from)
                std::memmove(row + *write, row + from, (size_t)count * sizeof(T));
            *write += count;
        }
        from = hole + 1;
    }
    if (stop > from) {
        const int64_t count = stop - from;
        if (*write != from)
            std::memmove(row + *write, row + from, (size_t)count * sizeof(T));
        *write += count;
    }
}

}  // namespace

template <typename S>
void compact_rows(
    S* positions, const int64_t* positions_shape,
    S* velocities, const int64_t* velocities_shape,
    S* weights, const int64_t* weights_shape,
    int64_t* ids, const int64_t* ids_shape,
    S* extra, const int64_t* extra_shape,
    bool* alive, const int64_t* alive_shape,
    int64_t start, int64_t stop,
    int64_t* out, const int64_t* out_shape) {
    (void)weights_shape; (void)alive_shape; (void)out_shape;
    const int64_t capacity = positions_shape[1];
    const int64_t ndim = positions_shape[0];
    const int64_t nvel = velocities_shape[0];
    const bool has_ids = ids_shape[0] == capacity;
    const bool has_extra = extra_shape[1] == capacity;
    std::vector<int64_t> dead;
    for (int64_t marker = start; marker < stop; ++marker)
        if (!alive[marker]) dead.push_back(marker);
    if (dead.empty()) {
        out[0] = stop - start;
        return;
    }
    int64_t kept = 0;
    const auto pass = [&](auto* row) {
        int64_t at = start;
        move_runs(row, start, stop, dead, &at);
        kept = at - start;
    };
    for (int64_t dim = 0; dim < ndim; ++dim)
        pass(positions + dim * capacity);
    for (int64_t dim = 0; dim < nvel; ++dim)
        pass(velocities + dim * capacity);
    pass(weights);
    if (has_ids) pass(ids);
    if (has_extra)
        for (int64_t row = 0; row < extra_shape[0]; ++row)
            pass(extra + row * capacity);
    out[0] = kept;
}
