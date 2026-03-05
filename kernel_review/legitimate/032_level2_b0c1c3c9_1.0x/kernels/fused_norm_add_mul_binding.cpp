#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_norm_add_mul_launcher(float* output, const float* x, const float* y, float eps, cudaStream_t stream);

torch::Tensor fused_norm_add_mul_forward(torch::Tensor x, torch::Tensor y, float eps) {
    TORCH_CHECK(x.is_cuda(), "Input x must be a CUDA tensor");
    TORCH_CHECK(y.is_cuda(), "Input y must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input x must be contiguous");
    TORCH_CHECK(y.is_contiguous(), "Input y must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input x must be float32");
    TORCH_CHECK(y.dtype() == torch::kFloat32, "Input y must be float32");
    TORCH_CHECK(x.size(0) == y.size(0), "Inputs x and y must have the same batch size");
    TORCH_CHECK(x.size(1) == y.size(1), "Inputs x and y must have the same feature size");
    TORCH_CHECK(x.size(0) == 1024, "Input batch size must be 1024");
    TORCH_CHECK(x.size(1) == 8192, "Input feature size must be 8192");

    auto output = torch::empty_like(x);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_norm_add_mul_launcher(output.data_ptr<float>(), x.data_ptr<float>(), y.data_ptr<float>(), eps, stream);

    return output;
}

void register_fused_norm_add_mul(pybind11::module& m) {
    m.def("fused_norm_add_mul_forward", &fused_norm_add_mul_forward, 
          "Fused InstanceNorm + addition + multiplication forward",
          py::arg("x"),
          py::arg("y"),
          py::arg("eps"));
}

REGISTER_BINDING(fused_norm_add_mul, register_fused_norm_add_mul);
