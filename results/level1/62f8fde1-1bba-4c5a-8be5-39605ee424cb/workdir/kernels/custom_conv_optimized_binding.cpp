
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void custom_conv_optimized_launcher(float* output, const float* input, const float* weight);

torch::Tensor custom_conv_optimized_forward(torch::Tensor input, torch::Tensor weight) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({8, 32, 512, 512}), "Input must be (8, 32, 512, 512)");
    TORCH_CHECK(weight.sizes() == torch::IntArrayRef({64, 32, 5, 9}), "Weight must be (64, 32, 5, 9)");
    
    auto output = torch::empty({8, 64, 508, 496}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call optimized CUDA launcher
    custom_conv_optimized_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>()
    );
    
    return output;
}

void register_custom_conv_optimized(pybind11::module& m) {
    m.def("custom_conv_optimized_forward", &custom_conv_optimized_forward, "Optimized custom convolution forward for specific dimensions");
}

REGISTER_BINDING(custom_conv_optimized, register_custom_conv_optimized);
