#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void matmul_cuda_forward(
    const float* A, const float* B, float* C,
    cudaStream_t stream);

torch::Tensor matmul_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "Input A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "Input B must be a CUDA tensor");
    TORCH_CHECK(A.is_contiguous(), "Input A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "Input B must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "Input B must be float32");
    TORCH_CHECK(A.scalar_type() == B.scalar_type(), "A and B must have the same scalar type");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2D matrices");
    TORCH_CHECK(A.size(1) == B.size(0), "A and B dimensions mismatch");

    // Create output tensor without initialization
    auto C = torch::empty({A.size(0), B.size(1)}, A.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    matmul_cuda_forward(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        stream
    );

    return C;
}

void register_matmul(pybind11::module& m) {
    m.def("matmul_forward", &matmul_forward,
          "Matrix multiplication forward using cuBLAS",
          py::arg("A"),
          py::arg("B"));
}

REGISTER_BINDING(matmul, register_matmul);
