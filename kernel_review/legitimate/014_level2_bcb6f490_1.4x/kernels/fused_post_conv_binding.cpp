#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_conv_launcher(float* output, const float* conv_out, const float* multiplier, cudaStream_t stream);

torch::Tensor fused_post_conv_forward(torch::Tensor conv_out, torch::Tensor multiplier) {
    // Input validation
    TORCH_CHECK(conv_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(conv_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(multiplier.is_cuda(), "Multiplier must be a CUDA tensor");
    TORCH_CHECK(multiplier.is_contiguous(), "Multiplier must be contiguous");
    TORCH_CHECK(multiplier.dtype() == torch::kFloat32, "Multiplier must be float32");
    TORCH_CHECK(multiplier.dim() == 4 && multiplier.size(1) == 1 && multiplier.size(2) == 1 && multiplier.size(3) == 1, 
               "Multiplier must have shape (out_channels, 1, 1, 1)");
    
    // Output shape: (16, 32, 16, 32, 32) [N, C, D, H, W]
    auto output = torch::empty({16, 32, 16, 32, 32}, conv_out.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_post_conv_launcher(output.data_ptr<float>(), conv_out.data_ptr<float>(), multiplier.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_post_conv(pybind11::module& m) {
    m.def("fused_post_conv_forward", &fused_post_conv_forward, 
          "Fused Post Convolution Operations (LeakyReLU + Multiply + LeakyReLU + MaxPool3D)",
          py::arg("conv_out"),
          py::arg("multiplier"));
}

REGISTER_BINDING(fused_post_conv, register_fused_post_conv);