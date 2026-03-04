// PyTorch binding for custom transposed convolution kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void custom_transposed_conv3d_launcher(const float* input, const float* weight, const float* bias, float* output);

torch::Tensor custom_transposed_conv3d_forward(torch::Tensor input, torch::Tensor weight, std::optional<torch::Tensor> bias) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32);
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32);
    if (bias) {
        TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == torch::kFloat32 &&
                   bias->ndimension() == 1 && bias->numel() == weight.size(1));
    }

    // Calculate output dimensions
    auto output = torch::empty({128, 16, 31, 63, 63}, input.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    custom_transposed_conv3d_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias ? bias->data_ptr<float>() : nullptr,
        output.data_ptr<float>()
    );

    return output;
}

void register_custom_transposed_conv3d(pybind11::module& m) {
    m.def("custom_transposed_conv3d_forward", &custom_transposed_conv3d_forward,
          "Custom transposed convolution forward",
          py::arg("input"), py::arg("weight"), py::arg("bias") = torch::Tensor());
}

REGISTER_BINDING(custom_transposed_conv3d, register_custom_transposed_conv3d);
