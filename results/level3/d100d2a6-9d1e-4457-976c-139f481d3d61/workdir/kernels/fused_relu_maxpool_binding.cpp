#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_relu_maxpool_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor fused_relu_maxpool_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({10, 64, 112, 112}), "Input shape must be (10, 64, 112, 112)");
    
    // Output shape: (10, 64, 56, 56)
    auto output = torch::empty({10, 64, 56, 56}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_relu_maxpool_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_relu_maxpool(pybind11::module& m) {
    m.def("fused_relu_maxpool_forward", &fused_relu_maxpool_forward, 
          "Fused ReLU + MaxPool2d forward",
          py::arg("input"));
}

REGISTER_BINDING(fused_relu_maxpool, register_fused_relu_maxpool);