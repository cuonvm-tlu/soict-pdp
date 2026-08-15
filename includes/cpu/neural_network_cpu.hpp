#pragma once

struct NeuralNetworkCPU {
    virtual ~NeuralNetworkCPU() = default;
    virtual float Forward(const float* input, const int* labels) = 0;
    virtual const float* Backward() = 0;
    virtual void Update(const float learning_rate) = 0;
    virtual float Predict(const float* input, const int* labels) = 0;
};
