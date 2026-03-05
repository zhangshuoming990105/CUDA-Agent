#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_max_sum_scale_launcher(float* output, const float* input, float scale_factor, cudaStream_t stream);

torch::Tensor fused_max_sum_scale_forward(torch::Tensor input, float scale_factor) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 2 && input.size(0) == 128 && input.size(1) == 32768, "Input must be (128, 32768)");
    
    auto output = torch::empty({128}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_max_sum_scale_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        scale_factor,
        stream
    );
    
    return output;
}

void register_fused_max_sum_scale(pybind11::module& m) {
    m.def("fused_max_sum_scale_forward", &fused_max_sum_scale_forward,
          "Fused max pooling, sum, and scaling forward",
          py::arg("input"),
          py::arg("scale_factor"));
}

REGISTER_BINDING(fused_max_sum_scale, register_fused_max_sum_scale);