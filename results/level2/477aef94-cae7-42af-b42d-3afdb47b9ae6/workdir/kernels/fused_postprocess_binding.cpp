#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocess_launcher(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w, cudaStream_t stream);

torch::Tensor fused_postprocess_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    int64_t n = input.size(0);
    int64_t c = input.size(1);
    int64_t h = input.size(2);
    int64_t w = input.size(3);
    
    fused_postprocess_launcher(output.data_ptr<float>(), input.data_ptr<float>(), n, c, h, w, stream);
    
    return output;
}

void register_fused_postprocess(pybind11::module& m) {
    m.def("fused_postprocess_forward", &fused_postprocess_forward,
          "Fused postprocessing kernel (add, min, gelu, multiply)",
          py::arg("input"));
}

REGISTER_BINDING(fused_postprocess, register_fused_postprocess);