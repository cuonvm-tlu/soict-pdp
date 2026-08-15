#pragma once

#include "cpu/activation_cpu.hpp"
#include "cpu/linear_layer_cpu.hpp"
#include "cpu/loss_cpu.hpp"
#include "cpu/neural_network_cpu.hpp"
#include "cpu/validation_cpu.hpp"
#include <memory>
#include <vector>

struct MNIST_NN_CPU : public NeuralNetworkCPU {
    MNIST_NN_CPU(const int batch_size);
    ~MNIST_NN_CPU() override = default;

    float Forward(const float* input, const int* labels) override;
    const float* Backward() override;
    void Update(const float learning_rate) override;
    float Predict(const float* input, const int* labels) override;

    const int _batch_size;
    std::unique_ptr<LinearLayerCPU> _fc1;
    std::unique_ptr<LinearLayerCPU> _fc2;
    std::unique_ptr<LinearLayerCPU> _fc3;
    std::unique_ptr<CrossEntropyLossCPU> _loss;

private:
    const float* _input;
    const int* _labels;
    std::vector<int> _predictions;
};
