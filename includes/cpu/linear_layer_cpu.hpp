#pragma once

#include "cpu/layer_cpu.hpp"
#include <vector>

class LinearLayerCPU : public LayerCPU {
public:
    LinearLayerCPU(int batch_size, int input_size, int output_size);
    ~LinearLayerCPU() override = default;

    int GetInputSize() const override { return _input_size; }
    int GetOutputSize() const override { return _output_size; }
    const float* GetWeights() const override { return _weights.data(); }
    const float* GetBias() const override { return _bias.data(); }
    const float* GetOutput() const override { return _output.data(); }
    const float* GetWeightGradients() const override { return _dW.data(); }
    const float* GetBiasGradients() const override { return _dB.data(); }

    void SetWeights(const float* weights);
    void SetBias(const float* bias);

    std::vector<float> GetWeightsCPU() const override { return _weights; }
    std::vector<float> GetBiasCPU() const override { return _bias; }
    std::vector<float> GetOutputCPU() const override { return _output; }

    const float* Forward(const float* input, std::unique_ptr<ActivationCPU> activation) override;
    const float* Backward(const float* dZ, const float* activation_prev_layer) override;
    void Update(float learning_rate) override;

private:
    int _batch_size;
    int _input_size;
    int _output_size;

    std::vector<float> _weights;
    std::vector<float> _bias;
    std::vector<float> _output;
    std::vector<float> _dW;
    std::vector<float> _dB;
    std::vector<float> _dZ;
};
