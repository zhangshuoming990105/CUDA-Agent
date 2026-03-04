#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_softmax_bias_scale_sigmoid_launcher(float* output, const float* input, const float* bias, float scaling_factor, cudaStream_t stream);

torch::Tensor fused_softmax_bias_scale_sigmoid_forward(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_softmax_bias_scale_sigmoid_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), scaling_factor, stream);
    
    return output;
}

void register_fused_softmax_bias_scale_sigmoid(pybind11::module& m) {
    m.def("fused_softmax_bias_scale_sigmoid_forward", &fused_softmax_bias_scale_sigmoid_forward,
          "Fused softmax along dim=1 + bias + scaling + sigmoid",
          py::arg("input"),
          py::arg("bias"),
          py::arg("scaling_factor"));
}

REGISTER_BINDING(fused_softmax_bias_scale_sigmoid, register_fused_softmax_bias_scale_sigmoid);