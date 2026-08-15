#include "cpu/linear_layer_cpu.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

LinearLayerCPU::LinearLayerCPU(int batch_size, int input_size, int output_size)
    : _batch_size(batch_size), _input_size(input_size), _output_size(output_size) {
    _weights.resize(_input_size * _output_size);
    _bias.resize(_output_size, 0.0f);
    _output.resize(_output_size * _batch_size, 0.0f);
    _dZ.resize(_input_size * _batch_size, 0.0f);
    _dW.resize(_input_size * _output_size, 0.0f);
    _dB.resize(_output_size, 0.0f);

    // He initialization matching CUDA version
    float stddev = std::sqrt(2.0f / _input_size);
    for (size_t i = 0; i < _weights.size(); ++i) {
        _weights[i] = stddev * (std::rand() / (RAND_MAX + 1.0f));
    }
}

void LinearLayerCPU::SetWeights(const float* weights) {
    std::copy(weights, weights + _weights.size(), _weights.begin());
}

void LinearLayerCPU::SetBias(const float* bias) {
    std::copy(bias, bias + _bias.size(), _bias.begin());
}

const float* LinearLayerCPU::Forward(const float* input, std::unique_ptr<ActivationCPU> activation) {
    std::fill(_dW.begin(), _dW.end(), 0.0f);
    std::fill(_dB.begin(), _dB.end(), 0.0f);

    for (int m = 0; m < _batch_size; ++m) {
        for (int n = 0; n < _output_size; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < _input_size; ++k) {
                sum += input[m * _input_size + k] * _weights[n * _input_size + k];
            }
            _output[m * _output_size + n] = sum + _bias[n];
        }
    }

    if (activation != nullptr) {
        (*activation)(_batch_size, _output_size, _output.data());
    }

    return _output.data();
}

const float* LinearLayerCPU::Backward(const float* dZ_next, const float* activation_prev_layer) {
    const int M = _batch_size;
    const int N = _output_size;
    const int K = _input_size;

    // Weight derivatives dW
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            float sum = 0.0f;
            for (int m = 0; m < M; ++m) {
                sum += dZ_next[m * N + n] * activation_prev_layer[m * K + k];
            }
            _dW[n * K + k] = sum / static_cast<float>(M);
        }
    }

    // Bias derivatives dB
    for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        for (int m = 0; m < M; ++m) {
            sum += dZ_next[m * N + n];
        }
        _dB[n] = sum / static_cast<float>(M);
    }

    // Input derivatives dZ
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float sum = 0.0f;
            for (int n = 0; n < N; ++n) {
                sum += dZ_next[m * N + n] * _weights[n * K + k];
            }
            float relu_mask = (activation_prev_layer[m * K + k] > 0.0f) ? 1.0f : 0.0f;
            _dZ[m * K + k] = sum * relu_mask;
        }
    }

    return _dZ.data();
}

void LinearLayerCPU::Update(float learning_rate) {
    for (size_t i = 0; i < _weights.size(); ++i) {
        _weights[i] -= learning_rate * _dW[i];
    }
    for (size_t i = 0; i < _bias.size(); ++i) {
        _bias[i] -= learning_rate * _dB[i];
    }
}
