#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void swish_kernel_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor swish_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    swish_kernel_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_swish_kernel(pybind11::module& m) {
    m.def("swish_forward", &swish_forward, "Swish activation forward", py::arg("input"));
}

REGISTER_BINDING(swish, register_swish_kernel);
