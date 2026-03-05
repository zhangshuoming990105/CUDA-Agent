#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void layernorm_launcher(float* output, const float* input, const float* weight, const float* bias,
                                    int batch_size, int seq_len, int dim, float eps, cudaStream_t stream);

torch::Tensor layernorm_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                int batch_size, int seq_len, int dim, float eps = 1e-05) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == batch_size, "Batch size mismatch");
    TORCH_CHECK(input.size(1) == seq_len, "Sequence length mismatch");
    TORCH_CHECK(input.size(2) == dim, "Dimension mismatch");
    TORCH_CHECK(weight.is_cuda() && weight.size(0) == dim, "Weight mismatch");
    TORCH_CHECK(bias.is_cuda() && bias.size(0) == dim, "Bias mismatch");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    layernorm_launcher(output.data_ptr<float>(), input.data_ptr<float>(), 
                       weight.data_ptr<float>(), bias.data_ptr<float>(),
                       batch_size, seq_len, dim, eps, stream);
    
    return output;
}

void register_layernorm_cuda(pybind11::module& m) {
    m.def("layernorm_forward", &layernorm_forward, "LayerNorm forward",
          py::arg("input"), py::arg("weight"), py::arg("bias"),
          py::arg("batch_size"), py::arg("seq_len"), py::arg("dim"),
          py::arg("eps") = 1e-05);
}

REGISTER_BINDING(layernorm_cuda, register_layernorm_cuda);
