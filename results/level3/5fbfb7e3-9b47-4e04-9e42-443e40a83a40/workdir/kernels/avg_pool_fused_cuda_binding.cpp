
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void avg_pool_fused_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor avg_pool_fused_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 64, 256, 256}), "Input shape must be (128, 64, 256, 256)");
    
    // Create output tensor
    auto output = torch::empty({128, 64, 128, 128}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    avg_pool_fused_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    return output;
}

void register_avg_pool_fused_cuda(pybind11::module& m) {
    m.def("avg_pool_fused_forward", &avg_pool_fused_forward, "Fused 2x2 average pooling forward");
}

REGISTER_BINDING(avg_pool_fused_cuda, register_avg_pool_fused_cuda);
