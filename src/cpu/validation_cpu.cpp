#include "cpu/validation_cpu.hpp"

void ArgMaxCPU(const float* predictions, int* output_labels, int num_classes, int batch_size) {
    for (int m = 0; m < batch_size; ++m) {
        int max_class = 0;
        float max_val = predictions[m * num_classes];
        for (int c = 1; c < num_classes; ++c) {
            float val = predictions[m * num_classes + c];
            if (val > max_val) {
                max_val = val;
                max_class = c;
            }
        }
        output_labels[m] = max_class;
    }
}

float ComputeAccuracyCPU(const int* predictions, const int* labels, int batch_size) {
    int correct_count = 0;
    for (int m = 0; m < batch_size; ++m) {
        if (predictions[m] == labels[m]) {
            correct_count++;
        }
    }
    return static_cast<float>(correct_count) / static_cast<float>(batch_size);
}
