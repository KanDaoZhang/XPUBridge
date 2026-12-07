#pragma once

__device__ inline float scale_value(float value, float factor) {
    return value * factor;
}
