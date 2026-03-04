#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocessing_launcher(float* output, const float* conv_out);

torch::Tensor fused_postprocessing_forward(torch::Tensor conv_out) {
    // Input validation
    TORCH_CHECK(conv_out.is_cuda() && conv_out.scalar_type() == torch::kFloat32);
    
    auto output = torch::empty({16, 1}, conv_out.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_postprocessing_launcher(output.data_ptr<float>(), conv_out.data_ptr<float>());
    
    return output;
}

void register_fused_postprocessing(pybind11::module& m) {
    m.def("fused_postprocessing_forward", &fused_postprocessing_forward,
          "Fused postprocessing kernel without bias addition");
}

REGISTER_BINDING(fused_postprocessing, register_fused_postprocessing);