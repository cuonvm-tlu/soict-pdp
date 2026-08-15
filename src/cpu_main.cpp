#include "cpu/mlp_mnist_cpu.hpp"
#include "load_mnist.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: ./mnist_cpu <path_to_mnist_data> [num_epochs]" << std::endl;
        return -1;
    }

    std::filesystem::path data_path(argv[1]);
    int num_epochs = (argc >= 3) ? std::atoi(argv[2]) : 5;

    std::cout << "==================================================" << std::endl;
    std::cout << "        MNIST Pure CPU Sequential Trainer         " << std::endl;
    std::cout << "==================================================" << std::endl;

    auto t_load_start = std::chrono::high_resolution_clock::now();
    MNISTDataSet mnist_training_data;
    mnist_training_data.ReadMNISTData(data_path / "train-images-idx3-ubyte", data_path / "train-labels-idx1-ubyte");

    MNISTDataSet mnist_validation_data;
    mnist_validation_data.ReadMNISTData(data_path / "t10k-images-idx3-ubyte", data_path / "t10k-labels-idx1-ubyte");
    auto t_load_end = std::chrono::high_resolution_clock::now();

    double load_time_ms = std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();
    std::cout << "Data loading time: " << load_time_ms << " ms" << std::endl;

    const int batchSize = 64;
    const std::vector<std::vector<float>>& trainingData = mnist_training_data.GetImages();
    const std::vector<uint8_t>& trainingLabels = mnist_training_data.GetLabels();
    const std::vector<std::vector<float>>& validationData = mnist_validation_data.GetImages();
    const std::vector<uint8_t>& validationLabels = mnist_validation_data.GetLabels();

    MNIST_NN_CPU model(batchSize);
    std::mt19937 rng(42);

    std::vector<float> input(784 * batchSize);
    std::vector<int> labels(batchSize);
    std::vector<float> val_input(784 * batchSize);
    std::vector<int> val_labels(batchSize);

    auto total_train_start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < num_epochs; ++epoch) {
        auto epoch_start = std::chrono::high_resolution_clock::now();

        std::vector<size_t> indices(trainingData.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), rng);

        float total_loss = 0.0f;
        int total_batches = 0;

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

            float loss = model.Forward(input.data(), labels.data());
            model.Backward();
            model.Update(0.01f);

            total_loss += loss;
            ++total_batches;
        }

        // Validation pass
        float total_accuracy = 0.0f;
        int val_batches = 0;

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

            float acc = model.Predict(val_input.data(), val_labels.data());
            total_accuracy += acc;
            ++val_batches;
        }

        auto epoch_end = std::chrono::high_resolution_clock::now();
        double epoch_ms = std::chrono::duration<double, std::milli>(epoch_end - epoch_start).count();

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Epoch [" << (epoch + 1) << "/" << num_epochs << "] "
                  << "Time: " << std::setw(8) << epoch_ms << " ms | "
                  << "Avg Loss: " << (total_loss / total_batches) << " | "
                  << "Val Acc: " << (total_accuracy / val_batches * 100.0f) << "%"
                  << std::endl;
    }

    auto total_train_end = std::chrono::high_resolution_clock::now();
    double total_train_ms = std::chrono::duration<double, std::milli>(total_train_end - total_train_start).count();

    std::cout << "--------------------------------------------------" << std::endl;
    std::cout << "Total CPU Training Time: " << total_train_ms << " ms" << std::endl;
    std::cout << "Average Epoch CPU Time:  " << (total_train_ms / num_epochs) << " ms" << std::endl;
    std::cout << "==================================================" << std::endl;

    return 0;
}
