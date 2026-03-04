
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_1x1_launcher(const float* input, const float* weight, float* output, cudaStream_t stream);

torch::Tensor conv_1x1_forward(torch::Tensor input, torch::Tensor weight) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 32, 256, 256}), "Input shape must be (128, 32, 256, 256)");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.sizes() == torch::IntArrayRef({64, 32, 1, 1}), "Weight shape must be (64, 32, 1, 1)");
    
    // Create output tensor
    auto output = torch::empty({128, 64, 256, 256}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    conv_1x1_launcher(input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    return output;
}

void register_conv_1x1_cuda(pybind11::module& m) {
    m.def("conv_1x1_forward", &conv_1x1_forward, "1x1 convolution forward");
}

REGISTER_BINDING(conv_1x1_cuda, register_conv_1x1_cuda);
