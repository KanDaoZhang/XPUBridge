#include "scale.cuh"

__global__ void scale_kernel(float *values, int length, float factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length) {
        values[i] = scale_value(values[i], factor);
    }
}
