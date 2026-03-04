// PyTorch binding for scaled softmax kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include "../binding_registry.h"

extern "C" void scaled_softmax_cuda_forward(const half* qk, half* output);

torch::Tensor scaled_softmax_cuda_forward_pytorch(torch::Tensor qk) {
    TORCH_CHECK(qk.is_cuda(), "qk must be a CUDA tensor");
    TORCH_CHECK(qk.dtype() == torch::kFloat16, "qk must be float16");
    TORCH_CHECK(qk.dim() == 4, "qk must be 4D");
    
    // Create output tensor
    auto output = torch::empty_like(qk);
    
    // Call the CUDA kernel
    scaled_softmax_cuda_forward(
        static_cast<const half*>(qk.data_ptr()),
        static_cast<half*>(output.data_ptr())
    );
    
    return output;
}

void register_scaled_softmax_cuda(pybind11::module& m) {
    m.def("scaled_softmax_forward", &scaled_softmax_cuda_forward_pytorch,
          "Scaled softmax kernel forward",
          py::arg("qk"));
}

REGISTER_BINDING(scaled_softmax_cuda, register_scaled_softmax_cuda);
