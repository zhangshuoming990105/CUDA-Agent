
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_conv_launcher(float* output, const float* input, const float* bias, cudaStream_t stream);

torch::Tensor fused_post_conv_forward(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    // Output shape: (128, 1, 1, 1)
    auto output = torch::empty({128, 1, 1, 1}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    fused_post_conv_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_post_conv(pybind11::module& m) {
    m.def("fused_post_conv_forward", &fused_post_conv_forward, "Fused post-conv operations",
          py::arg("input"), py::arg("bias"));
}

REGISTER_BINDING(fused_post_conv, register_fused_post_conv);
