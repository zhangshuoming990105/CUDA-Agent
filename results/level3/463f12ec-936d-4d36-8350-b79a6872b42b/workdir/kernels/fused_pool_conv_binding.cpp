
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_max_pool_conv_launcher(const float* input, const float* weight, const float* bias, float* output, cudaStream_t stream);

torch::Tensor fused_max_pool_conv_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    auto output = torch::empty({10, 64, 224, 224}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_max_pool_conv_launcher(input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
                                output.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_pool_conv(pybind11::module& m) {
    m.def("fused_max_pool_conv_forward", &fused_max_pool_conv_forward,
          "Fused Max Pool + Conv Forward");
}

REGISTER_BINDING(fused_pool_conv, register_fused_pool_conv);
