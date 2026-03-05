#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void diagonal_mult_launcher(const float* A, const float* B, float* output);

torch::Tensor diagonal_mult_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "Input A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "Input B must be a CUDA tensor");
    TORCH_CHECK(A.is_contiguous(), "Input A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "Input B must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "Input B must be float32");

    auto output = torch::empty_like(B);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    diagonal_mult_launcher(A.data_ptr<float>(), B.data_ptr<float>(), output.data_ptr<float>());

    return output;
}

void register_diagonal_mult(pybind11::module& m) {
    m.def("diagonal_mult_forward", &diagonal_mult_forward, 
          "Diagonal matrix multiplication forward",
          py::arg("A"),
          py::arg("B"));
}

REGISTER_BINDING(diagonal_mult, register_diagonal_mult);
