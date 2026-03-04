#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_relu_hardswish_optimized_launcher(float* output, const float* input, int batch_size, int channels, int height, int width, cudaStream_t stream);

torch::Tensor fused_relu_hardswish_optimized_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_relu_hardswish_optimized_launcher(output.data_ptr<float>(), input.data_ptr<float>(), 
                                          input.size(0), input.size(1), input.size(2), input.size(3), stream);
    
    return output;
}

void register_fused_relu_hardswish_optimized(pybind11::module& m) {
    m.def("fused_relu_hardswish_optimized_forward", &fused_relu_hardswish_optimized_forward, 
          "Optimized Fused ReLU + HardSwish forward");
}

REGISTER_BINDING(fused_relu_hardswish_optimized, register_fused_relu_hardswish_optimized);
