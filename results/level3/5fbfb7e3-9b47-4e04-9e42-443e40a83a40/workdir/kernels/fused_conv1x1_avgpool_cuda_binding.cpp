
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_conv1x1_avgpool_launcher(const float* input, const float* weight, float* output, cudaStream_t stream);

torch::Tensor fused_conv1x1_avgpool_forward(torch::Tensor input, torch::Tensor weight) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 32, 256, 256}), "Input shape must be (128, 32, 256, 256)");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.sizes() == torch::IntArrayRef({64, 32, 1, 1}), "Weight shape must be (64, 32, 1, 1)");
    
    // Create output tensor
    auto output = torch::empty({128, 64, 128, 128}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_conv1x1_avgpool_launcher(input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_conv1x1_avgpool_cuda(pybind11::module& m) {
    m.def("fused_conv1x1_avgpool_forward", &fused_conv1x1_avgpool_forward, "Fused 1x1 convolution + 2x2 average pooling forward");
}

REGISTER_BINDING(fused_conv1x1_avgpool_cuda, register_fused_conv1x1_avgpool_cuda);
