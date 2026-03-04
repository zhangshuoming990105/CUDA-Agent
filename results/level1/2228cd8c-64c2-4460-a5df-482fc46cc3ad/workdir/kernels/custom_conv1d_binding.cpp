#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void custom_conv1d_launcher(float* output, const float* input, const float* weight);

torch::Tensor custom_conv1d_forward(torch::Tensor input, torch::Tensor weight) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dtype() == torch::kFloat32);
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({64, 64, 524280}));
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dtype() == torch::kFloat32);
    TORCH_CHECK(weight.sizes() == torch::IntArrayRef({128, 64, 3}));
    
    auto output = torch::empty({64, 128, 174758}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    custom_conv1d_launcher(output.data_ptr<float>(), input.data_ptr<float>(), weight.data_ptr<float>());
    
    return output;
}

void register_custom_conv1d(pybind11::module& m) {
    m.def("custom_conv1d_forward", &custom_conv1d_forward, "Custom 1D convolution kernel");
}

REGISTER_BINDING(custom_conv1d, register_custom_conv1d);
