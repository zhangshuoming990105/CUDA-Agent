#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void gelu_fused_after_cublas_launcher(float* output, const float* fc_out, int batch_size, int seq_len, int dim, cudaStream_t stream);

torch::Tensor gelu_fused_after_cublas_forward(torch::Tensor fc_out, int batch_size, int seq_len, int dim) {
    TORCH_CHECK(fc_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(fc_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(fc_out.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(fc_out.numel() == batch_size * seq_len * dim, "Input size mismatch");
    
    auto output = torch::empty_like(fc_out);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    gelu_fused_after_cublas_launcher(output.data_ptr<float>(), fc_out.data_ptr<float>(), batch_size, seq_len, dim, stream);
    
    return output;
}

void register_gelu_fused_cuda(pybind11::module& m) {
    m.def("gelu_fused_after_cublas_forward", &gelu_fused_after_cublas_forward, "Fused Gelu after cublas forward",
          py::arg("fc_out"), py::arg("batch_size"), py::arg("seq_len"), py::arg("dim"));
}

REGISTER_BINDING(gelu_fused_cuda, register_gelu_fused_cuda);
