#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_all_launcher(const float* input, const float* weight, const float* conv_bias, const float* bias, float* output, cudaStream_t stream);


torch::Tensor fused_all_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor conv_bias, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 3, 16, 32, 32}), "Input must have shape (128, 3, 16, 32, 32)");

    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.sizes() == torch::IntArrayRef({3, 16, 3, 3, 3}), "Weight must have shape (3, 16, 3, 3, 3)");

    TORCH_CHECK(conv_bias.is_cuda(), "Conv bias must be a CUDA tensor");
    TORCH_CHECK(conv_bias.is_contiguous(), "Conv bias must be contiguous");
    TORCH_CHECK(conv_bias.dtype() == torch::kFloat32, "Conv bias must be float32");
    TORCH_CHECK(conv_bias.sizes() == torch::IntArrayRef({16}), "Conv bias must have shape (16)");

    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.sizes() == torch::IntArrayRef({1, 1, 1, 1}), "Bias must have shape (1, 1, 1, 1)");

    // Output shape: (128, 1, 31, 63, 63)
    auto output = torch::empty({128, 1, 31, 63, 63}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    fused_all_launcher(input.data_ptr<float>(), weight.data_ptr<float>(), conv_bias.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), stream);

    return output;
}


void register_fused_all_kernel(pybind11::module& m) {
    m.def("fused_all_forward", &fused_all_forward,
          "Fused Transposed Convolution, Bias, LogSumExp, HardSwish, Subtraction, and Clamping forward",
          py::arg("input"), py::arg("weight"), py::arg("conv_bias"), py::arg("bias"));
}


REGISTER_BINDING(fused_all_kernel, register_fused_all_kernel);
