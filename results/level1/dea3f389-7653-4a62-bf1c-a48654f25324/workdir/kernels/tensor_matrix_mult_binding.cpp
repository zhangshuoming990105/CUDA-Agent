#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void tensor_matrix_mult_launcher(float* output, const float* A, const float* B, cudaStream_t stream);

torch::Tensor tensor_matrix_mult_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "Input A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "Input B must be a CUDA tensor");
    TORCH_CHECK(A.is_contiguous(), "Input A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "Input B must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "Input B must be float32");
    
    auto output = torch::empty({8, 256, 512, 768}, A.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    tensor_matrix_mult_launcher(output.data_ptr<float>(), A.data_ptr<float>(), B.data_ptr<float>(), stream);
    return output;
}

void register_tensor_matrix_mult(pybind11::module& m) {
    m.def("tensor_matrix_mult_forward", &tensor_matrix_mult_forward, 
          "4D tensor-matrix multiplication forward",
          py::arg("A"),
          py::arg("B"));
}

REGISTER_BINDING(tensor_matrix_mult, register_tensor_matrix_mult);
