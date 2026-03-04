#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void optimized_sum_launcher(
    const float* input,
    const float* weight_sum,
    const float bias_sum,
    float* output,
    cudaStream_t stream
);

torch::Tensor optimized_sum_forward(torch::Tensor input, torch::Tensor weight_sum, float bias_sum) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight_sum.is_cuda(), "Weight sum must be a CUDA tensor");
    TORCH_CHECK(weight_sum.is_contiguous(), "Weight sum must be contiguous");
    TORCH_CHECK(weight_sum.dtype() == torch::kFloat32, "Weight sum must be float32");
    
    auto output = torch::empty({1024}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    optimized_sum_launcher(
        input.data_ptr<float>(),
        weight_sum.data_ptr<float>(),
        bias_sum,
        output.data_ptr<float>(),
        stream
    );
    
    return output.unsqueeze(-1);
}

void register_optimized_sum(pybind11::module& m) {
    m.def("optimized_sum_forward", &optimized_sum_forward,
          "Optimized sum forward",
          py::arg("input"),
          py::arg("weight_sum"),
          py::arg("bias_sum"));
}

REGISTER_BINDING(optimized_sum, register_optimized_sum);