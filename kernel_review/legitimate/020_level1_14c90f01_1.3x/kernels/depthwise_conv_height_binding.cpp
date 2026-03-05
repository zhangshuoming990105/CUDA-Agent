
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void depthwise_conv_height_launcher(const float* input, const float* weight, float* output, cudaStream_t stream);

torch::Tensor depthwise_conv_height_forward(torch::Tensor input, torch::Tensor weight) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    
    auto output = torch::empty({64, 8, 510, 512}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    depthwise_conv_height_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_depthwise_conv_height(pybind11::module& m) {
    m.def("depthwise_conv_height_forward", &depthwise_conv_height_forward,
          "Depthwise convolution along height",
          py::arg("input"),
          py::arg("weight"));
}

REGISTER_BINDING(depthwise_conv_height, register_depthwise_conv_height);
