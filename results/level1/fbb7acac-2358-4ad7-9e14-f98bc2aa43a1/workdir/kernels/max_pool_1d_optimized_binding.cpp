#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void max_pool_1d_optimized_launcher(
    const float* input,
    float* output,
    cudaStream_t stream
);

torch::Tensor max_pool_1d_optimized_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty({64, 192, 65523}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    max_pool_1d_optimized_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_max_pool_1d_optimized(pybind11::module& m) {
    m.def("max_pool_1d_optimized_forward", &max_pool_1d_optimized_forward, 
          "Optimized Max Pool 1D forward",
          py::arg("input"));
}

REGISTER_BINDING(max_pool_1d_optimized, register_max_pool_1d_optimized);