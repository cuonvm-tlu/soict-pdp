#pragma once

#include "cpu/activation_cpu.hpp"
#include <memory>
#include <vector>

class LayerCPU {
public:
    virtual ~LayerCPU() = default;
    virtual const float* Forward(const float* input, std::unique_ptr<ActivationCPU> activation) = 0;
    virtual const float* Backward(const float* dZ, const float* activation_prev_layer) = 0;
    virtual void Update(float learning_rate) = 0;

    virtual int GetInputSize() const = 0;
    virtual int GetOutputSize() const = 0;
    virtual const float* GetWeights() const = 0;
    virtual const float* GetBias() const = 0;
    virtual const float* GetOutput() const = 0;
    virtual const float* GetWeightGradients() const = 0;
    virtual const float* GetBiasGradients() const = 0;
    virtual std::vector<float> GetWeightsCPU() const = 0;
    virtual std::vector<float> GetBiasCPU() const = 0;
    virtual std::vector<float> GetOutputCPU() const = 0;
};
