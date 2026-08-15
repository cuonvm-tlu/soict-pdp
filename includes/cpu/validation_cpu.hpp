#pragma once

#include <vector>

void ArgMaxCPU(const float* predictions, int* output_labels, int num_classes, int batch_size);
float ComputeAccuracyCPU(const int* predictions, const int* labels, int batch_size);
