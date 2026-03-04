
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocess_optimized_launcher(const float* x, const float* conv_bias, const float* custom_bias, float scaling_factor, float* output, cudaStream_t stream);

torch::Tensor fused_postprocess_optimized_forward(torch::Tensor x, torch::Tensor conv_bias, torch::Tensor custom_bias, float scaling_factor) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(conv_bias.is_cuda(), "Conv bias must be a CUDA tensor");
    TORCH_CHECK(conv_bias.is_contiguous(), "Conv bias must be contiguous");
    TORCH_CHECK(conv_bias.dtype() == torch::kFloat32, "Conv bias must be float32");
    
    TORCH_CHECK(custom_bias.is_cuda(), "Custom bias must be a CUDA tensor");
    TORCH_CHECK(custom_bias.is_contiguous(), "Custom bias must be contiguous");
    TORCH_CHECK(custom_bias.dtype() == torch::kFloat32, "Custom bias must be float32");
    
    auto output = torch::empty({16, 64, 1, 128, 128}, x.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_postprocess_optimized_launcher(
        x.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        custom_bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_postprocess_optimized(pybind11::module& m) {
    m.def("fused_postprocess_optimized_forward", &fused_postprocess_optimized_forward, 
          "Optimized fused postprocess kernel",
          py::arg("x"),
          py::arg("conv_bias"),
          py::arg("custom_bias"),
          py::arg("scaling_factor"));
}

REGISTER_BINDING(fused_postprocess_optimized, register_fused_postprocess_optimized);
