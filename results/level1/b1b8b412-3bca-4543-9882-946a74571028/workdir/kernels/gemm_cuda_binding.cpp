#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file (wait, we used .cpp, but it's okay)
extern "C" void gemm_cuda_launcher(
    float* C,
    const float* A,
    const float* B,
    int M, int K, int N,
    cudaStream_t stream);

// PyTorch wrapper for GEMM
torch::Tensor gemm_forward(torch::Tensor A, torch::Tensor B) {
    // Input validation
    TORCH_CHECK(A.is_cuda(), "A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "B must be a CUDA tensor");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "B must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");

    // Check dimensions
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch for multiplication");

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    // Create output tensor
    auto C = torch::empty({M, N}, A.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    gemm_cuda_launcher(
        C.data_ptr<float>(),
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        M, K, N,
        stream
    );

    return C;
}

// Registration function
void register_gemm(pybind11::module& m) {
    m.def("gemm_forward", &gemm_forward, 
          "Matrix multiplication forward using cuBLAS",
          py::arg("A"),
          py::arg("B"));
}

// Auto-register
REGISTER_BINDING(gemm, register_gemm);
