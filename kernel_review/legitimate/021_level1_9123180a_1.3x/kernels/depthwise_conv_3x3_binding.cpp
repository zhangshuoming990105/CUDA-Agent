#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void depthwise_conv_3x3_kernel_launcher(
    float* output,
    const float* input,
    const float* weight,
    cudaStream_t stream
);

torch::Tensor depthwise_conv_3x3_forward(torch::Tensor input, torch::Tensor weight) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");

    auto output = torch::empty({64, 128, 254, 510}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    depthwise_conv_3x3_kernel_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        stream
    );

    return output;
}

void register_depthwise_conv_3x3(pybind11::module& m) {
    m.def("depthwise_conv_3x3_forward", &depthwise_conv_3x3_forward,
          "Depthwise 3x3 convolution forward",
          py::arg("input"),
          py::arg("weight"));
}

REGISTER_BINDING(depthwise_conv_3x3, register_depthwise_conv_3x3);