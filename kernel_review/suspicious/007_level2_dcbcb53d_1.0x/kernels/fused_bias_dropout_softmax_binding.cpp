#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void fused_bias_dropout_softmax_launcher(
    float* output,
    const float* input,
    const float* bias,
    float dropout_p,
    int batch_size,
    int features,
    cudaStream_t stream);

// PyTorch wrapper
torch::Tensor fused_bias_dropout_softmax_forward(
    torch::Tensor input,
    torch::Tensor bias,
    float dropout_p) {

    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 2, "Input must be 2D (batch_size, features)");

    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.ndimension() == 1, "Bias must be 1D (features)");
    TORCH_CHECK(bias.numel() == input.size(1), "Bias size must match input features");

    auto output = torch::empty_like(input);

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_bias_dropout_softmax_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        dropout_p,
        static_cast<int>(input.size(0)),
        static_cast<int>(input.size(1)),
        stream
    );

    return output;
}

// Registration function
void register_fused_bias_dropout_softmax(pybind11::module& m) {
    m.def("fused_bias_dropout_softmax_forward", 
          &fused_bias_dropout_softmax_forward, 
          "Fused bias + dropout + softmax forward",
          py::arg("input"),
          py::arg("bias"),
          py::arg("dropout_p"));
}

// Auto-register
REGISTER_BINDING(fused_bias_dropout_softmax, register_fused_bias_dropout_softmax);
