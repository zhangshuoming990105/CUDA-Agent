#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void custom_conv_transpose_launcher(
    float* output,
    const float* input,
    const float* weight,
    const float* bias,
    cudaStream_t stream
);

torch::Tensor custom_conv_transpose_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {

    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 128 && input.size(1) == 64 && 
                input.size(2) == 256 && input.size(3) == 256);

    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.size(0) == 64 && weight.size(1) == 64 && 
                weight.size(2) == 3 && weight.size(3) == 3);

    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.size(0) == 64);

    auto output = torch::empty({128, 64, 258, 258}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    custom_conv_transpose_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        stream
    );

    return output;
}

void register_custom_conv_transpose(pybind11::module& m) {
    m.def("custom_conv_transpose_forward", &custom_conv_transpose_forward,
          "Custom ConvTranspose forward for kernel_size=3, stride=1",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"));
}

REGISTER_BINDING(custom_conv_transpose, register_custom_conv_transpose);
