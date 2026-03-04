#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void sum_reduction_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor sum_reduction_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty({128, 1, 4095}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    sum_reduction_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_sum_reduction(pybind11::module& m) {
    m.def("sum_reduction_forward", &sum_reduction_forward, 
          "Sum reduction over dimension 1",
          py::arg("input"));
}

REGISTER_BINDING(sum_reduction, register_sum_reduction);