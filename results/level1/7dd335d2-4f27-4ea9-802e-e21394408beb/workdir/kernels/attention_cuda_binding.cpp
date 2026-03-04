// PyTorch binding for custom attention kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include "../binding_registry.h"

extern "C" void attention_cuda_forward(
    const half* Q, const half* K, const half* V, half* output);

torch::Tensor attention_cuda_forward_pytorch(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda(), "Q must be a CUDA tensor");
    TORCH_CHECK(K.is_cuda(), "K must be a CUDA tensor");
    TORCH_CHECK(V.is_cuda(), "V must be a CUDA tensor");
    
    TORCH_CHECK(Q.dtype() == torch::kFloat16, "Q must be float16");
    TORCH_CHECK(K.dtype() == torch::kFloat16, "K must be float16");
    TORCH_CHECK(V.dtype() == torch::kFloat16, "V must be float16");
    
    TORCH_CHECK(Q.scalar_type() == K.scalar_type() && K.scalar_type() == V.scalar_type(),
                "All tensors must have the same type");
    
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4,
                "All tensors must be 4D");
    
    // Create output tensor
    auto output = torch::empty_like(Q);
    
    // Call the CUDA kernel
    attention_cuda_forward(
        static_cast<const half*>(Q.data_ptr()),
        static_cast<const half*>(K.data_ptr()),
        static_cast<const half*>(V.data_ptr()),
        static_cast<half*>(output.data_ptr())
    );
    
    return output;
}

void register_attention_cuda(pybind11::module& m) {
    m.def("attention_forward", &attention_cuda_forward_pytorch,
          "Custom attention kernel forward",
          py::arg("Q"), py::arg("K"), py::arg("V"));
}

REGISTER_BINDING(attention_cuda, register_attention_cuda);
