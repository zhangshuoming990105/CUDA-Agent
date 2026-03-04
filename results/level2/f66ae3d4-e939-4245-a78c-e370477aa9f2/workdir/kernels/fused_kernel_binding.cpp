
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_kernel_launcher(float* output, const float* linear_out, cudaStream_t stream);

torch::Tensor fused_kernel_forward(torch::Tensor linear_out) {
    TORCH_CHECK(linear_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(linear_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(linear_out.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(linear_out.sizes() == torch::IntArrayRef({1024, 8192}), "Input shape must be (1024, 8192)");
    
    auto output = torch::empty({1024, 1}, linear_out.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_kernel_launcher(output.data_ptr<float>(), linear_out.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_kernel(pybind11::module& m) {
    m.def("fused_kernel_forward", &fused_kernel_forward, "Fused post-processing kernel", py::arg("linear_out"));
}

REGISTER_BINDING(fused_kernel, register_fused_kernel);
