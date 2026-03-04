#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void matvec_launcher(float* output, const float* A, const float* B, cudaStream_t stream);

torch::Tensor matvec_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "Input A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "Input B must be a CUDA tensor");
    TORCH_CHECK(A.is_contiguous(), "Input A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "Input B must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "Input B must be float32");
    TORCH_CHECK(A.dim() == 2, "Input A must be 2D matrix");
    TORCH_CHECK(B.dim() == 2, "Input B must be 2D vector");

    auto output = torch::empty({2048, 1}, A.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    matvec_launcher(
        output.data_ptr<float>(),
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        stream
    );

    return output;
}

void register_matvec(pybind11::module& m) {
    m.def("matvec_forward", &matvec_forward,
          "Matrix-vector multiplication forward",
          py::arg("A"),
          py::arg("B"));
}

REGISTER_BINDING(matvec, register_matvec);
