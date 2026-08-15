#include "cpu/mlp_mnist_cpu.hpp"

MNIST_NN_CPU::MNIST_NN_CPU(const int batch_size) : _batch_size(batch_size), _input(nullptr), _labels(nullptr) {
    _fc1 = std::make_unique<LinearLayerCPU>(_batch_size, 784, 50);
    _fc2 = std::make_unique<LinearLayerCPU>(_batch_size, 50, 50);
    _fc3 = std::make_unique<LinearLayerCPU>(_batch_size, 50, 10);
    _loss = std::make_unique<CrossEntropyLossCPU>(10, _batch_size);
    _predictions.resize(_batch_size, 0);
}

float MNIST_NN_CPU::Forward(const float* input, const int* labels) {
    _input = input;
    _labels = labels;

    const float* output = _fc1->Forward(input, std::make_unique<ReLUCPU>());
    output = _fc2->Forward(output, std::make_unique<ReLUCPU>());
    output = _fc3->Forward(output, nullptr);

    return (*_loss)(output, labels);
}

const float* MNIST_NN_CPU::Backward() {
    const float* d_dZ = _loss->Backward();
    d_dZ = _fc3->Backward(d_dZ, _fc2->GetOutput());
    d_dZ = _fc2->Backward(d_dZ, _fc1->GetOutput());
    d_dZ = _fc1->Backward(d_dZ, _input);
    return d_dZ;
}

void MNIST_NN_CPU::Update(const float learning_rate) {
    _fc3->Update(learning_rate);
    _fc2->Update(learning_rate);
    _fc1->Update(learning_rate);
}

float MNIST_NN_CPU::Predict(const float* input, const int* labels) {
    const float* output = _fc1->Forward(input, std::make_unique<ReLUCPU>());
    output = _fc2->Forward(output, std::make_unique<ReLUCPU>());
    output = _fc3->Forward(output, std::make_unique<LogSoftMaxCPU>());
    ArgMaxCPU(output, _predictions.data(), 10, _batch_size);
    return ComputeAccuracyCPU(_predictions.data(), labels, _batch_size);
}
