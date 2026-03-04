#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void adaptive_avg_pool_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor adaptive_avg_pool_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(1) == 1280, "Input must have 1280 channels");
    TORCH_CHECK(input.size(2) == 7 && input.size(3) == 7, "Input must be 7x7");
    
    auto output = torch::empty({10, 1280, 1, 1}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    adaptive_avg_pool_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_adaptive_avg_pool(pybind11::module& m) {
    m.def("adaptive_avg_pool_forward", &adaptive_avg_pool_forward, 
          "Adaptive Average Pooling forward");
}

REGISTER_BINDING(adaptive_avg_pool, register_adaptive_avg_pool);