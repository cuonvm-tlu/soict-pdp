#include "cpu/loss_cpu.hpp"
#include <algorithm>
#include <cmath>

CrossEntropyLossCPU::CrossEntropyLossCPU(const int num_classes, const int batch_size)
    : _num_classes(num_classes), _batch_size(batch_size) {
    _dZ.resize(_num_classes * _batch_size, 0.0f);
    _predictions.resize(_num_classes * _batch_size, 0.0f);
}

float CrossEntropyLossCPU::operator()(const float* values, const int* labels) {
    float total_loss = 0.0f;

    for (int m = 0; m < _batch_size; ++m) {
        float max_val = -1e30f;
        for (int j = 0; j < _num_classes; ++j) {
            max_val = std::max(max_val, values[m * _num_classes + j]);
        }

        float sum = 0.0f;
        for (int j = 0; j < _num_classes; ++j) {
            sum += std::exp(values[m * _num_classes + j] - max_val);
        }

        const int label = labels[m];
        float log_softmax_label = 0.0f;

        for (int j = 0; j < _num_classes; ++j) {
            float softmax = std::exp(values[m * _num_classes + j] - max_val) / sum;
            _predictions[m * _num_classes + j] = std::log(softmax + 1e-8f);

            if (j == label) {
                log_softmax_label = _predictions[m * _num_classes + j];
            }

            _dZ[m * _num_classes + j] = softmax - (j == label ? 1.0f : 0.0f);
        }

        total_loss += -log_softmax_label;
    }

    return total_loss / static_cast<float>(_batch_size);
}

const float* CrossEntropyLossCPU::Backward() {
    return _dZ.data();
}
