#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_nhwc_to_nchw_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor fused_nhwc_to_nchw_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    // Input shape: (8, 14, 124, 122, 64)
    // Output shape: (8, 64, 14, 124, 122)
    auto output = torch::empty({8, 64, 14, 124, 122}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    fused_nhwc_to_nchw_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_nhwc_to_nchw(pybind11::module& m) {
    m.def("fused_nhwc_to_nchw_forward", &fused_nhwc_to_nchw_forward, 
          "Fused NHWC to NCHW conversion");
}

REGISTER_BINDING(fused_nhwc_to_nchw, register_fused_nhwc_to_nchw);
