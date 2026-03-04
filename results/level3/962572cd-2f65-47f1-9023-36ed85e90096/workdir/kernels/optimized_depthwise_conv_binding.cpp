#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void optimized_depthwise_conv_launcher(float* output, const float* input, const float* weight, cudaStream_t stream);

torch::Tensor optimized_depthwise_conv_forward(torch::Tensor input, torch::Tensor weight) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 10 && input.size(1) == 672 && input.size(2) == 224 && input.size(3) == 224, 
               "Input must have shape [10, 672, 224, 224]");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.size(0) == 672 && weight.size(1) == 1 && weight.size(2) == 5 && weight.size(3) == 5, 
               "Weight must have shape [672, 1, 5, 5]");
    
    // Create output tensor
    auto output = torch::empty({10, 672, 112, 112}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    optimized_depthwise_conv_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_optimized_depthwise_conv(pybind11::module& m) {
    m.def("optimized_depthwise_conv_forward", &optimized_depthwise_conv_forward,
          "Optimized Depthwise convolution 5x5 stride 2");
}

REGISTER_BINDING(optimized_depthwise_conv, register_optimized_depthwise_conv);
