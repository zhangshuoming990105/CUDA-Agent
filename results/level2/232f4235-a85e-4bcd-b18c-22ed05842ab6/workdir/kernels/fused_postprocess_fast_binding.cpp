#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocess_fast_launcher(float* output, const float* input);

torch::Tensor fused_postprocess_fast_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 128 && input.size(1) == 128 && 
                input.size(2) == 126 && input.size(3) == 126, 
                "Input must have shape (128, 128, 126, 126)");
    
    auto output = torch::empty({128, 128, 63, 63}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_postprocess_fast_launcher(output.data_ptr<float>(), input.data_ptr<float>());
    
    return output;
}

void register_fused_postprocess_fast(pybind11::module& m) {
    m.def("fused_postprocess_fast_forward", &fused_postprocess_fast_forward, 
          "Fast fused postprocess kernel (subtract1, tanh, subtract2, avg_pool)");
}

REGISTER_BINDING(fused_postprocess_fast, register_fused_postprocess_fast);
