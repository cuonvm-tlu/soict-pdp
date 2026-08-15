#pragma once

#include <vector>

struct LossCPU {
    virtual ~LossCPU() = default;
    virtual float operator()(const float* predictions, const int* labels) = 0;
    virtual const float* Backward() = 0;
};

class CrossEntropyLossCPU : public LossCPU {
public:
    CrossEntropyLossCPU(const int num_classes, const int batch_size);
    ~CrossEntropyLossCPU() override = default;

    float operator()(const float* values, const int* labels) override;
    const float* Backward() override;

    const float* GetPredictions() const { return _predictions.data(); }

private:
    std::vector<float> _dZ;
    std::vector<float> _predictions;
    const int _num_classes;
    const int _batch_size;
};
