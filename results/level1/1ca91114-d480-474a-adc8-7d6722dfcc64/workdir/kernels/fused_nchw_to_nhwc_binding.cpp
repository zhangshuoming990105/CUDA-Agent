#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_nchw_to_nhwc_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor fused_nchw_to_nhwc_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    // Input shape: (8, 3, 16, 128, 128)
    // Output shape: (8, 16, 128, 128, 3)
    auto output = torch::empty({8, 16, 128, 128, 3}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    fused_nchw_to_nhwc_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_nchw_to_nhwc(pybind11::module& m) {
    m.def("fused_nchw_to_nhwc_forward", &fused_nchw_to_nhwc_forward, 
          "Fused NCHW to NHWC conversion");
}

REGISTER_BINDING(fused_nchw_to_nhwc, register_fused_nchw_to_nhwc);
