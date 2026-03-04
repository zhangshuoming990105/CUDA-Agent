#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void relu_launcher(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w, cudaStream_t stream);

torch::Tensor relu_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    relu_launcher(output.data_ptr<float>(), input.data_ptr<float>(),
                  input.size(0), input.size(1), input.size(2), input.size(3),
                  stream);
    
    return output;
}

void register_relu_cuda(pybind11::module& m) {
    m.def("relu_forward", &relu_forward, "ReLU forward", py::arg("input"));
}

REGISTER_BINDING(relu_cuda, register_relu_cuda);
