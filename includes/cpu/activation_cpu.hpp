#pragma once

struct ActivationCPU {
    virtual ~ActivationCPU() = default;
    virtual void operator()(const int batch_size,
                            const int output_size,
                            float* value) = 0;
};

struct ReLUCPU : public ActivationCPU {
    void operator()(const int batch_size,
                    const int output_size,
                    float* value) override;
};

struct LogSoftMaxCPU : public ActivationCPU {
    void operator()(const int batch_size,
                    const int output_size,
                    float* value) override;
};
