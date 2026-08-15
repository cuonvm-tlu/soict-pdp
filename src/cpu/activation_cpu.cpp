#include "cpu/activation_cpu.hpp"
#include <algorithm>
#include <cmath>

void ReLUCPU::operator()(const int batch_size,
                        const int output_size,
                        float* value) {
    const int total_size = batch_size * output_size;
    for (int i = 0; i < total_size; ++i) {
        value[i] = std::max(0.0f, value[i]);
    }
}

void LogSoftMaxCPU::operator()(const int batch_size,
                               const int output_size,
                               float* value) {
    for (int b = 0; b < batch_size; ++b) {
        float* row = value + b * output_size;
        float max_val = -1e30f;
        for (int j = 0; j < output_size; ++j) {
            if (row[j] > max_val) {
                max_val = row[j];
            }
        }

        float sum = 0.0f;
        for (int j = 0; j < output_size; ++j) {
            sum += std::exp(row[j] - max_val);
        }

        for (int j = 0; j < output_size; ++j) {
            float softmax = std::exp(row[j] - max_val) / sum;
            row[j] = std::log(softmax + 1e-8f);
        }
    }
}
