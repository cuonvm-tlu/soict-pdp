# MNIST Classifier: CUDA GPU Parallel vs Sequential CPU Capstone Project

A high-performance C++/CUDA implementation of a Multi-Layer Perceptron (MLP) trained from scratch on the MNIST dataset. 

This project serves as a parallel computing capstone suite, featuring:
1. **Pure Sequential C++ Implementation (`mnist_cpu`)**: Strictly CPU-only neural network components without any CUDA dependencies or memory transfers.
2. **CUDA Parallel GPU Implementation (`mnist_cuda`)**: Highly optimized CUDA kernels utilizing custom backpropagation, cutlass GEMM, and parallel reduction.
3. **Benchmarking & Accuracy Verification Harness (`mnist_benchmark`)**: High-resolution timing system (`std::chrono` & `cudaEvent_t`) comparing CPU vs GPU performance, reporting host-to-device (H2D) / device-to-host (D2H) memory transfer overheads, computing the **Speedup Factor** $S = \frac{T_{\text{CPU}}}{T_{\text{CUDA}}}$, and verifying loss/accuracy numerical equivalence.
4. **Google Colab Support (`MNIST_CUDA_Colab.ipynb`)**: End-to-end Jupyter Notebook tailored for Colab GPU environments (Tesla T4, V100, A100, L4).

---

## 📁 Repository Structure

```
MNIST_CUDA/
├── CMakeLists.txt              # CMake build configuration for CPU, CUDA & Benchmark targets
├── MNIST_CUDA_Colab.ipynb      # Google Colab automated setup & benchmark visualization notebook
├── README.md                   # Project documentation
├── data/                       # Directory storing raw MNIST binary dataset files
├── external/
│   └── cutlass/                # NVIDIA Cutlass matrix multiplication library
├── includes/
│   ├── cpu/                    # Pure C++ CPU neural network headers
│   │   ├── activation_cpu.hpp
│   │   ├── layer_cpu.hpp
│   │   ├── linear_layer_cpu.hpp
│   │   ├── loss_cpu.hpp
│   │   ├── mlp_mnist_cpu.hpp
│   │   ├── neural_network_cpu.hpp
│   │   └── validation_cpu.hpp
│   ├── activation.cuh          # CUDA activation kernels
│   ├── linear_layer.cuh        # CUDA linear layer & GEMM wrappers
│   ├── load_mnist.hpp          # Decoupled MNIST C++ binary dataset reader
│   ├── loss.cuh                # CUDA cross-entropy loss kernels
│   ├── mlp_mnist.cuh           # CUDA MLP model container
│   └── validation.cuh          # CUDA accuracy & argmax evaluation
└── src/
    ├── cpu/                    # Pure C++ CPU neural network implementations
    │   ├── activation_cpu.cpp
    │   ├── linear_layer_cpu.cpp
    │   ├── loss_cpu.cpp
    │   ├── mlp_mnist_cpu.cpp
    │   └── validation_cpu.cpp
    ├── activation.cu           # CUDA activation implementations
    ├── benchmark.cu            # Comprehensive CPU vs GPU benchmark suite
    ├── cpu_main.cpp            # Sequential CPU training executable entry point
    ├── linear_layer.cu         # CUDA linear layer backpropagation & weight updates
    ├── load_mnist.cpp          # C++ MNIST dataset loader implementation
    ├── loss.cu                 # CUDA LogSoftmax and CrossEntropy loss kernels
    ├── main.cu                 # Parallel CUDA training executable entry point
    └── validation.cu           # CUDA prediction evaluation kernels
```

---

## 🛠️ Build Requirements

- **C++ Compiler**: GCC `g++` (>= 9.0) or Clang `clang++` (>= 11.0) with C++17 support.
- **CMake**: Version >= 3.22.
- **CUDA Toolkit** *(Optional for CPU-only builds, required for CUDA targets)*: Version >= 11.0.
- **PyTorch / LibTorch** *(Optional)*: If detected, enables PyTorch comparison baselines (`torch_speedtest`).

---

## 🚀 Building the Project

1. **Clone Repository & Submodules**:
   ```bash
   git clone https://github.com/MrNeRF/MNIST_CUDA.git
   cd MNIST_CUDA
   git submodule update --init --recursive
   ```

2. **Download MNIST Dataset**:
   ```bash
   mkdir -p data && cd data
   curl -O https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
   curl -O https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
   curl -O https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
   curl -O https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz
   gunzip *.gz
   cd ..
   ```

3. **Compile Executables via CMake**:
   ```bash
   mkdir -p build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release
   make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
   cd ..
   ```

---

## 💻 Running Executables

### 1. Pure Sequential CPU Trainer (`mnist_cpu`)
Trains the MLP using 100% C++ CPU computations:
```bash
./build/mnist_cpu ./data [num_epochs]
# Example:
./build/mnist_cpu ./data 5
```

### 2. Parallel CUDA GPU Trainer (`mnist_cuda`)
Trains the MLP using CUDA kernels:
```bash
./build/mnist_cuda ./data [num_epochs]
# Example:
./build/mnist_cuda ./data 5
```

### 3. Combined Benchmarking Framework (`mnist_benchmark`)
Runs both CPU and CUDA implementations on identical batches, comparing timings, transfer overheads, speedup, and numerical equivalence:
```bash
./build/mnist_benchmark ./data [num_epochs] [batch_size]
# Example:
./build/mnist_benchmark ./data 5 64
```

---

## ⚡ Google Colab Execution

An interactive Jupyter Notebook [`MNIST_CUDA_Colab.ipynb`](MNIST_CUDA_Colab.ipynb) is included in the root directory.

1. Upload `MNIST_CUDA_Colab.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime -> Change runtime type -> T4 GPU** (or V100/A100).
3. Run all cells sequentially. The notebook will:
   - Check GPU hardware (`nvidia-smi`).
   - Automatically download and extract the MNIST dataset.
   - Build all project executables (`mnist_cpu`, `mnist_cuda`, `mnist_benchmark`).
   - Execute benchmark sweeps across batch sizes (16, 32, 64, 128, 256).
   - Generate performance comparison plots (Execution Time vs Batch Size, Speedup Ratio $S$).

---

## 📊 Performance Metrics & Speedup Formula

The benchmarking framework measures:
- **Host-to-Device Transfer ($T_{\text{H2D}}$)**: Time spent copying image batch tensors and labels from host RAM to GPU VRAM.
- **GPU Kernel Execution Time ($T_{\text{Kernel}}$)**: Time spent executing matrix multiplications, activations, loss calculation, and weight updates on the GPU (`cudaEvent_t`).
- **Sequential CPU Execution Time ($T_{\text{CPU}}$)**: High-resolution (`std::chrono`) CPU pipeline execution time.
- **Speedup Factor ($S$)**:
  $$S = \frac{T_{\text{CPU}}}{T_{\text{CUDA\_Total}}}$$

---

## 🧪 Verification & Correctness

The `mnist_benchmark` harness initializes CPU and GPU models with identical weights/random seeds (`srand(42)`) and verifies that:
- Max Loss Difference $\max |\text{Loss}_{\text{CPU}} - \text{Loss}_{\text{CUDA}}| < 10^{-3}$
- Validation Accuracy aligns between CPU and CUDA implementations across all training epochs.
# soict-pdp
