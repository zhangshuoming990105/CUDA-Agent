#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void fused_gru_linear_launcher(float* output, const float* input, const float* weight, const float* bias,
                                          int batch_size, int seq_len, int input_size, int output_size,
                                          cudaStream_t stream);

// PyTorch wrapper
torch::Tensor fused_gru_linear_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                        int batch_size, int seq_len) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    int input_size = input.size(-1);
    int output_size = weight.size(0);
    
    auto output = torch::empty({batch_size * seq_len, output_size}, 
                               torch::dtype(torch::kFloat32).device(input.device()));
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_gru_linear_launcher(
        static_cast<float*>(output.data_ptr()),
        static_cast<const float*>(input.data_ptr()),
        static_cast<const float*>(weight.data_ptr()),
        static_cast<const float*>(bias.data_ptr()),
        batch_size, seq_len, input_size, output_size,
        stream
    );
    
    return output;
}

// Registration function
void register_fused_gru_linear(pybind11::module& m) {
    m.def("fused_gru_linear_forward", &fused_gru_linear_forward, 
          "Fused GRU linear layer forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("batch_size"),
          py::arg("seq_len"));
}

// Auto-register
REGISTER_BINDING(fused_gru_linear, register_fused_gru_linear);