#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void custom_matmul_launcher(float* C, const float* A, const float* B, cudaStream_t stream);

torch::Tensor custom_matmul_forward(torch::Tensor A, torch::Tensor B) {
    // Input validation
    TORCH_CHECK(A.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(A.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(B.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(B.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "Input must be float32");

    auto C = torch::empty({32768, 32768}, A.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    custom_matmul_launcher(C.data_ptr<float>(), A.data_ptr<float>(), B.data_ptr<float>(), stream);
    
    return C;
}

void register_custom_matmul(pybind11::module& m) {
    m.def("custom_matmul_forward", &custom_matmul_forward, 
          "Custom matrix multiplication forward",
          py::arg("A"),
          py::arg("B"));
}

REGISTER_BINDING(custom_matmul, register_custom_matmul);
