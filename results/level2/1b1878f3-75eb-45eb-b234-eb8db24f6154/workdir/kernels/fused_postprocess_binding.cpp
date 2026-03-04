#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocess_launcher(float* output, const float* matmul_result);

torch::Tensor fused_postprocess_forward(torch::Tensor matmul_result) {
    TORCH_CHECK(matmul_result.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(matmul_result.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(matmul_result.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(matmul_result.size(0) == 1024 && matmul_result.size(1) == 8192, "Input must be (1024, 8192)");
    
    auto output = torch::empty({1024, 1}, matmul_result.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_postprocess_launcher(output.data_ptr<float>(), matmul_result.data_ptr<float>());
    
    return output;
}

void register_fused_postprocess(pybind11::module& m) {
    m.def("fused_postprocess_forward", &fused_postprocess_forward, 
          "Fused postprocess after matrix multiplication");
}

REGISTER_BINDING(fused_postprocess, register_fused_postprocess);
