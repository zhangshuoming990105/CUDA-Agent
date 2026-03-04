#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void softmax_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor softmax_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    softmax_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_softmax_kernel(pybind11::module& m) {
    m.def("softmax_forward", &softmax_forward, 
          "Softmax forward",
          py::arg("input"));
}

REGISTER_BINDING(softmax_kernel, register_softmax_kernel);
