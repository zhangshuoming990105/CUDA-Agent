#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_sigmoid_launcher(float* output, const float* input,
                                             const float* bias);

extern "C" void fused_bias_logsumexp_launcher(float* output, const float* input,
                                              const float* bias);

torch::Tensor bias_sigmoid_fused_forward(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_bias_sigmoid_launcher(output.data_ptr<float>(),
                               input.data_ptr<float>(),
                               bias.data_ptr<float>());
    
    return output;
}

torch::Tensor bias_logsumexp_fused_forward(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty({16384}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_bias_logsumexp_launcher(output.data_ptr<float>(),
                                 input.data_ptr<float>(),
                                 bias.data_ptr<float>());
    
    return output;
}

void register_fused_bias_activation(pybind11::module& m) {
    m.def("bias_sigmoid_fused_forward", &bias_sigmoid_fused_forward,
          "Fused Bias + Sigmoid",
          py::arg("input"), py::arg("bias"));
    
    m.def("bias_logsumexp_fused_forward", &bias_logsumexp_fused_forward,
          "Fused Bias + LogSumExp",
          py::arg("input"), py::arg("bias"));
}

REGISTER_BINDING(fused_bias_activation, register_fused_bias_activation);