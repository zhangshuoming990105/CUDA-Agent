#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_matmul_launcher(float* output, const float* cublas_out, const float* bias);

torch::Tensor fused_post_matmul_forward(torch::Tensor cublas_out, torch::Tensor bias) {
    TORCH_CHECK(cublas_out.is_cuda() && bias.is_cuda(), "All tensors must be CUDA tensors");
    TORCH_CHECK(cublas_out.is_contiguous() && bias.is_contiguous(), "All tensors must be contiguous");
    TORCH_CHECK(cublas_out.dtype() == torch::kFloat32 && bias.dtype() == torch::kFloat32, "All tensors must be float32");
    TORCH_CHECK(cublas_out.size(0) == 128 && cublas_out.size(1) == 32768, "cublas_out must have shape [128, 32768]");
    TORCH_CHECK(bias.size(0) == 32768, "bias must have shape [32768]");

    auto output = torch::empty_like(cublas_out);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_post_matmul_launcher(output.data_ptr<float>(), cublas_out.data_ptr<float>(), bias.data_ptr<float>());

    return output;
}

void register_fused_post_matmul(pybind11::module& m) {
    m.def("fused_post_matmul_forward", &fused_post_matmul_forward,
          "Fused bias addition, swish activation, and scaling after matrix multiplication",
          py::arg("cublas_out"), py::arg("bias"));
}

REGISTER_BINDING(fused_post_matmul, register_fused_post_matmul);
