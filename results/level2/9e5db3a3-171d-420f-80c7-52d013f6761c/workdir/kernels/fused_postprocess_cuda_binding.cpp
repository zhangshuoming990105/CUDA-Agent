
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocess_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor fused_postprocess_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty({128, 16}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_postprocess_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    // Reshape to (128, 16, 1, 1, 1)
    return output.reshape({128, 16, 1, 1, 1});
}

void register_fused_postprocess_cuda(pybind11::module& m) {
    m.def("fused_postprocess_forward", &fused_postprocess_forward,
          "Fused postprocess kernel");
}

REGISTER_BINDING(fused_postprocess_cuda, register_fused_postprocess_cuda);
