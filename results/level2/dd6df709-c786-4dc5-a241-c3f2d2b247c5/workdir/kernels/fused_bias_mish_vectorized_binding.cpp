
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_mish_vectorized_launcher(float* output, const float* conv_out, const float* bias, cudaStream_t stream);

torch::Tensor fused_bias_mish_vectorized_forward(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(conv_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(conv_out.ndimension() == 4, "Input must be 4D tensor");
    TORCH_CHECK(conv_out.numel() % 4 == 0, "Input must be divisible by 4 for vectorization");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.ndimension() == 1, "Bias must be 1D tensor");
    TORCH_CHECK(bias.size(0) == conv_out.size(1), "Bias size must match channels");
    
    auto output = torch::empty_like(conv_out);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_bias_mish_vectorized_launcher(
        output.data_ptr<float>(),
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_bias_mish_vectorized(pybind11::module& m) {
    m.def("fused_bias_mish_vectorized_forward", &fused_bias_mish_vectorized_forward, "Vectorized fused bias + two mish activations", py::arg("conv_out"), py::arg("bias"));
}

REGISTER_BINDING(fused_bias_mish_vectorized, register_fused_bias_mish_vectorized);
