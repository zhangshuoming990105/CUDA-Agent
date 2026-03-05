#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_gelu_softmax_launcher(float* output, const float* matmul_out, const float* bias, int batch_size, int features, cudaStream_t stream);

torch::Tensor fused_bias_gelu_softmax_forward(torch::Tensor matmul_out, torch::Tensor bias) {
    // Input validation
    TORCH_CHECK(matmul_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(matmul_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(matmul_out.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.ndimension() == 1, "Bias must be 1D");
    TORCH_CHECK(matmul_out.size(1) == bias.size(0), "Bias size mismatch");

    auto output = torch::empty_like(matmul_out);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_bias_gelu_softmax_launcher(
        output.data_ptr<float>(),
        matmul_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        matmul_out.size(0),
        matmul_out.size(1),
        stream
    );
    
    return output;
}

void register_fused_bias_gelu_softmax(pybind11::module& m) {
    m.def("fused_bias_gelu_softmax_forward", &fused_bias_gelu_softmax_forward, 
          "Fused bias + GELU + Softmax forward",
          py::arg("matmul_out"),
          py::arg("bias"));
}

REGISTER_BINDING(fused_bias_gelu_softmax, register_fused_bias_gelu_softmax);