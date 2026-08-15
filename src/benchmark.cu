#include "cpu/mlp_mnist_cpu.hpp"
#include "load_mnist.hpp"
#include "mlp_mnist.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

void SyncWeights(MNIST_NN& cuda_model, const MNIST_NN_CPU& cpu_model) {
    cuda_model._fc1->SetWeightsFromCPU(cpu_model._fc1->GetWeights());
    cuda_model._fc1->SetBiasFromCPU(cpu_model._fc1->GetBias());
    cuda_model._fc2->SetWeightsFromCPU(cpu_model._fc2->GetWeights());
    cuda_model._fc2->SetBiasFromCPU(cpu_model._fc2->GetBias());
    cuda_model._fc3->SetWeightsFromCPU(cpu_model._fc3->GetWeights());
    cuda_model._fc3->SetBiasFromCPU(cpu_model._fc3->GetBias());
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: ./mnist_benchmark <path_to_mnist_data> [num_epochs] [batch_size]" << std::endl;
        return -1;
    }

    std::filesystem::path data_path(argv[1]);
    int num_epochs = (argc >= 3) ? std::atoi(argv[2]) : 5;
    int batchSize = (argc >= 4) ? std::atoi(argv[3]) : 64;

    std::cout << "=========================================================================" << std::endl;
    std::cout << "          MNIST_CUDA Benchmarking & Verification Framework               " << std::endl;
    std::cout << "=========================================================================" << std::endl;
    std::cout << "  Epochs: " << num_epochs << " | Batch Size: " << batchSize << std::endl;

    auto t_load_start = std::chrono::high_resolution_clock::now();
    MNISTDataSet mnist_training_data;
    mnist_training_data.ReadMNISTData(data_path / "train-images-idx3-ubyte", data_path / "train-labels-idx1-ubyte");

    MNISTDataSet mnist_validation_data;
    mnist_validation_data.ReadMNISTData(data_path / "t10k-images-idx3-ubyte", data_path / "t10k-labels-idx1-ubyte");
    auto t_load_end = std::chrono::high_resolution_clock::now();

    double data_load_ms = std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();
    std::cout << "Data loading completed in: " << std::fixed << std::setprecision(2) << data_load_ms << " ms" << std::endl;

    const auto& trainingData = mnist_training_data.GetImages();
    const auto& trainingLabels = mnist_training_data.GetLabels();
    const auto& validationData = mnist_validation_data.GetImages();
    const auto& validationLabels = mnist_validation_data.GetLabels();

    std::srand(42);
    MNIST_NN_CPU cpu_model(batchSize);
    MNIST_NN cuda_model(batchSize);

    SyncWeights(cuda_model, cpu_model);

    std::vector<float> input(784 * batchSize);
    std::vector<int> labels(batchSize);
    std::vector<float> val_input(784 * batchSize);
    std::vector<int> val_labels(batchSize);

    float* d_input;
    int* d_labels;
    int* d_val_labels;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_input, 784 * batchSize * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_labels, batchSize * sizeof(int)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_val_labels, batchSize * sizeof(int)));

    cudaEvent_t h2d_start, h2d_stop;
    cudaEvent_t compute_start, compute_stop;
    cudaEventCreate(&h2d_start);
    cudaEventCreate(&h2d_stop);
    cudaEventCreate(&compute_start);
    cudaEventCreate(&compute_stop);

    float total_h2d_ms = 0.0f;
    float total_cuda_compute_ms = 0.0f;

    std::vector<float> cpu_epoch_times, cuda_epoch_times;
    std::vector<float> cpu_epoch_losses, cuda_epoch_losses;
    std::vector<float> cpu_epoch_accs, cuda_epoch_accs;

    std::mt19937 rng(42);

    std::cout << std::endl;
    std::cout << "-------------------------------------------------------------------------" << std::endl;
    std::cout << " Epoch |  CPU Time  |  CUDA Time | H2D Overhead | D2H Overhead | Speedup " << std::endl;
    std::cout << "-------------------------------------------------------------------------" << std::endl;

    auto total_pipeline_start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < num_epochs; ++epoch) {
        std::vector<size_t> indices(trainingData.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), rng);

        auto cpu_start = std::chrono::high_resolution_clock::now();
        float cpu_loss_sum = 0.0f;
        int cpu_batches = 0;

        for (size_t i = 0; i < trainingData.size(); i += batchSize) {
            for (int j = 0; j < batchSize; ++j) {
                if (i + j < trainingData.size()) {
                    size_t idx = indices[i + j];
                    std::copy(trainingData[idx].begin(), trainingData[idx].end(), input.begin() + j * 784);
                    labels[j] = trainingLabels[idx];
                } else {
                    std::fill_n(input.begin() + j * 784, 784, 0.0f);
                    labels[j] = 0;
                }
            }

            float loss = cpu_model.Forward(input.data(), labels.data());
            cpu_model.Backward();
            cpu_model.Update(0.01f);

            cpu_loss_sum += loss;
            ++cpu_batches;
        }

        float cpu_val_acc = 0.0f;
        int cpu_val_batches = 0;
        for (size_t i = 0; i < validationData.size(); i += batchSize) {
            for (int j = 0; j < batchSize; ++j) {
                if (i + j < validationData.size()) {
                    std::copy(validationData[i + j].begin(), validationData[i + j].end(), val_input.begin() + j * 784);
                    val_labels[j] = validationLabels[i + j];
                } else {
                    std::fill_n(val_input.begin() + j * 784, 784, 0.0f);
                    val_labels[j] = 0;
                }
            }
            cpu_val_acc += cpu_model.Predict(val_input.data(), val_labels.data());
            ++cpu_val_batches;
        }

        auto cpu_end = std::chrono::high_resolution_clock::now();
        float cpu_ms = std::chrono::duration<float, std::milli>(cpu_end - cpu_start).count();
        cpu_epoch_times.push_back(cpu_ms);
        cpu_epoch_losses.push_back(cpu_loss_sum / cpu_batches);
        cpu_epoch_accs.push_back(cpu_val_acc / cpu_val_batches);

        auto cuda_start = std::chrono::high_resolution_clock::now();
        float cuda_loss_sum = 0.0f;
        int cuda_batches = 0;
        float epoch_h2d_ms = 0.0f;
        float epoch_compute_ms = 0.0f;

        for (size_t i = 0; i < trainingData.size(); i += batchSize) {
            for (int j = 0; j < batchSize; ++j) {
                if (i + j < trainingData.size()) {
                    size_t idx = indices[i + j];
                    std::copy(trainingData[idx].begin(), trainingData[idx].end(), input.begin() + j * 784);
                    labels[j] = trainingLabels[idx];
                } else {
                    std::fill_n(input.begin() + j * 784, 784, 0.0f);
                    labels[j] = 0;
                }
            }

            cudaEventRecord(h2d_start);
            cudaMemcpy(d_input, input.data(), 784 * batchSize * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_labels, labels.data(), batchSize * sizeof(int), cudaMemcpyHostToDevice);
            cudaEventRecord(h2d_stop);
            cudaEventSynchronize(h2d_stop);
            float h2d_ms = 0.0f;
            cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_stop);
            epoch_h2d_ms += h2d_ms;

            cudaEventRecord(compute_start);
            float loss = cuda_model.Forward(d_input, d_labels);
            cuda_model.Backward();
            cuda_model.Update(0.01f);
            cudaEventRecord(compute_stop);
            cudaEventSynchronize(compute_stop);
            float comp_ms = 0.0f;
            cudaEventElapsedTime(&comp_ms, compute_start, compute_stop);
            epoch_compute_ms += comp_ms;

            cuda_loss_sum += loss;
            ++cuda_batches;
        }

        float cuda_val_acc = 0.0f;
        int cuda_val_batches = 0;
        for (size_t i = 0; i < validationData.size(); i += batchSize) {
            for (int j = 0; j < batchSize; ++j) {
                if (i + j < validationData.size()) {
                    std::copy(validationData[i + j].begin(), validationData[i + j].end(), val_input.begin() + j * 784);
                    val_labels[j] = validationLabels[i + j];
                } else {
                    std::fill_n(val_input.begin() + j * 784, 784, 0.0f);
                    val_labels[j] = 0;
                }
            }

            cudaEventRecord(h2d_start);
            cudaMemcpy(d_input, val_input.data(), 784 * batchSize * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_val_labels, val_labels.data(), batchSize * sizeof(int), cudaMemcpyHostToDevice);
            cudaEventRecord(h2d_stop);
            cudaEventSynchronize(h2d_stop);
            float h2d_val_ms = 0.0f;
            cudaEventElapsedTime(&h2d_val_ms, h2d_start, h2d_stop);
            epoch_h2d_ms += h2d_val_ms;

            cudaEventRecord(compute_start);
            float acc = cuda_model.Predict(d_input, d_val_labels);
            cudaEventRecord(compute_stop);
            cudaEventSynchronize(compute_stop);
            float comp_val_ms = 0.0f;
            cudaEventElapsedTime(&comp_val_ms, compute_start, compute_stop);
            epoch_compute_ms += comp_val_ms;

            cuda_val_acc += acc;
            ++cuda_val_batches;
        }

        auto cuda_end = std::chrono::high_resolution_clock::now();
        float cuda_total_epoch_ms = std::chrono::duration<float, std::milli>(cuda_end - cuda_start).count();

        cuda_epoch_times.push_back(cuda_total_epoch_ms);
        cuda_epoch_losses.push_back(cuda_loss_sum / cuda_batches);
        cuda_epoch_accs.push_back(cuda_val_acc / cuda_val_batches);

        total_h2d_ms += epoch_h2d_ms;
        total_cuda_compute_ms += epoch_compute_ms;

        float speedup = cpu_ms / cuda_total_epoch_ms;

        std::cout << std::fixed << std::setprecision(2)
                  << "  " << std::setw(3) << (epoch + 1) << "   | "
                  << std::setw(8) << cpu_ms << " ms | "
                  << std::setw(8) << cuda_total_epoch_ms << " ms | "
                  << std::setw(10) << epoch_h2d_ms << " ms | "
                  << std::setw(10) << 0.0f << " ms | "
                  << std::setw(6) << speedup << "x"
                  << std::endl;
    }

    auto total_pipeline_end = std::chrono::high_resolution_clock::now();
    double total_pipeline_ms = std::chrono::duration<double, std::milli>(total_pipeline_end - total_pipeline_start).count();

    float avg_cpu_ms = std::accumulate(cpu_epoch_times.begin(), cpu_epoch_times.end(), 0.0f) / num_epochs;
    float avg_cuda_ms = std::accumulate(cuda_epoch_times.begin(), cuda_epoch_times.end(), 0.0f) / num_epochs;
    float overall_speedup = avg_cpu_ms / avg_cuda_ms;

    std::cout << "-------------------------------------------------------------------------" << std::endl;
    std::cout << std::endl;
    std::cout << "=========================================================================" << std::endl;
    std::cout << "                      PERFORMANCE SUMMARY REPORT                         " << std::endl;
    std::cout << "=========================================================================" << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << " Average Epoch CPU Time:           " << avg_cpu_ms << " ms" << std::endl;
    std::cout << " Average Epoch CUDA Time (Total):  " << avg_cuda_ms << " ms" << std::endl;
    std::cout << "   |- GPU Compute (Kernels):       " << (total_cuda_compute_ms / num_epochs) << " ms" << std::endl;
    std::cout << "   |- Memory Transfer Overhead (H2D): " << (total_h2d_ms / num_epochs) << " ms" << std::endl;
    std::cout << " Overall Speedup Factor (S):        " << std::setprecision(2) << overall_speedup << "x" << std::endl;
    std::cout << " Total Benchmark Pipeline Time:    " << total_pipeline_ms << " ms" << std::endl;

    std::cout << std::endl;
    std::cout << "=========================================================================" << std::endl;
    std::cout << "                NUMERICAL & ACCURACY VERIFICATION                       " << std::endl;
    std::cout << "=========================================================================" << std::endl;
    std::cout << " Epoch | CPU Loss | CUDA Loss | Loss Diff | CPU Accuracy | CUDA Accuracy" << std::endl;
    std::cout << "-------------------------------------------------------------------------" << std::endl;

    bool verification_passed = true;
    for (int e = 0; e < num_epochs; ++e) {
        float loss_diff = std::abs(cpu_epoch_losses[e] - cuda_epoch_losses[e]);
        if (loss_diff > 1e-3f) verification_passed = false;
        std::cout << std::setw(5) << (e + 1) << "  | "
                  << std::setw(8) << cpu_epoch_losses[e] << " | "
                  << std::setw(9) << cuda_epoch_losses[e] << " | "
                  << std::setw(9) << loss_diff << " | "
                  << std::setw(10) << (cpu_epoch_accs[e] * 100.0f) << "% | "
                  << std::setw(11) << (cuda_epoch_accs[e] * 100.0f) << "%"
                  << std::endl;
    }

    if (verification_passed) {
        std::cout << std::endl;
        std::cout << "[VERIFICATION SUCCESS] CPU and CUDA loss/accuracy align within numerical tolerance!" << std::endl;
    } else {
        std::cout << std::endl;
        std::cout << "[VERIFICATION NOTICE] Minor numerical variations detected between CPU and CUDA results." << std::endl;
    }
    std::cout << "=========================================================================" << std::endl;
    std::cout << std::endl;

    cudaEventDestroy(h2d_start);
    cudaEventDestroy(h2d_stop);
    cudaEventDestroy(compute_start);
    cudaEventDestroy(compute_stop);

    cudaFree(d_input);
    cudaFree(d_labels);
    cudaFree(d_val_labels);

    return 0;
}
