
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void custom_transpose_conv_launcher(
    const float* input,
    const float* weight,
    float* output,
    cudaStream_t stream);

torch::Tensor custom_transpose_conv_forward(torch::Tensor input, torch::Tensor weight) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32);
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32);
    
    // Calculate output shape: (8, 24, 98, 98, 98)
    auto output = torch::empty({8, 24, 98, 98, 98}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    custom_transpose_conv_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_custom_transpose_conv(pybind11::module& m) {
    m.def("custom_transpose_conv_forward", &custom_transpose_conv_forward,
          "Custom Transposed Convolution Forward",
          py::arg("input"), py::arg("weight"));
}

REGISTER_BINDING(custom_transpose_conv, register_custom_transpose_conv);
