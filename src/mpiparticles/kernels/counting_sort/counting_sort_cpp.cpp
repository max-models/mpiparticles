// Stable counting sort of markers by an integer key, dead ones after the alive.
//
// C++ version of counting_sort_pyccel.py: same arguments and result.

#include <cstdint>

extern "C" void counting_sort(
    int64_t* keys, const int64_t* keys_shape,
    bool* alive, const int64_t* alive_shape,
    int64_t* starts, const int64_t* starts_shape,
    int64_t* order, const int64_t* order_shape) {
    (void)alive_shape;
    (void)order_shape;
    const int64_t num_keys = starts_shape[0] - 2;
    const int64_t num_markers = keys_shape[0];
    for (int64_t key = 0; key <= num_keys + 1; ++key) starts[key] = 0;
    for (int64_t marker = 0; marker < num_markers; ++marker) {
        int64_t key = num_keys;
        if (alive[marker]) {
            key = keys[marker];
            if (key < 0 || key >= num_keys) {
                starts[0] = -1;
                return;
            }
        }
        starts[key + 1]++;
    }
    for (int64_t key = 0; key < num_keys; ++key) starts[key + 1] += starts[key];
    for (int64_t marker = 0; marker < num_markers; ++marker) {
        const int64_t key = alive[marker] ? keys[marker] : num_keys;
        order[starts[key]++] = marker;
    }
    for (int64_t key = num_keys + 1; key >= 1; --key) starts[key] = starts[key - 1];
    starts[0] = 0;
}
