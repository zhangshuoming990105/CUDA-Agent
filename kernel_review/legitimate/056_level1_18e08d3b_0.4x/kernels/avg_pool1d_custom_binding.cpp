#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void avg_pool1d_custom_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor avg_pool1d_custom_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 3, "Input must be 3-dimensional");
    TORCH_CHECK(input.size(0) == 64 && input.size(1) == 128 && input.size(2) == 65536, 
                "Input shape must be (64, 128, 65536)");
    
    // Create output tensor with correct shape
    auto output = torch::empty({64, 128, 65537}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    avg_pool1d_custom_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_avg_pool1d_custom(pybind11::module& m) {
    m.def("avg_pool1d_custom_forward", &avg_pool1d_custom_forward, 
          "Custom 1D average pooling forward");
}

REGISTER_BINDING(avg_pool1d_custom, register_avg_pool1d_custom);
