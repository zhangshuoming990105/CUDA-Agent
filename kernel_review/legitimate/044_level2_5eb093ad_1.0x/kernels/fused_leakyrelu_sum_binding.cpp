#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_leakyrelu_sum_launcher(const float* input, float* output, int64_t n, float negative_slope, cudaStream_t stream);

torch::Tensor fused_leakyrelu_sum_forward(torch::Tensor input, float negative_slope) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_leakyrelu_sum_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.numel(),
        negative_slope,
        stream
    );
    
    return output;
}

void register_fused_leakyrelu_sum(pybind11::module& m) {
    m.def("fused_leakyrelu_sum_forward", &fused_leakyrelu_sum_forward,
          "Fused LeakyReLU + Element-wise Sum forward",
          py::arg("input"),
          py::arg("negative_slope"));
}

REGISTER_BINDING(fused_leakyrelu_sum, register_fused_leakyrelu_sum);
