#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocess_launcher(
    const float* linear_out, float* output,
    cudaStream_t stream);

torch::Tensor fused_postprocess_forward(torch::Tensor linear_out) {
    
    TORCH_CHECK(linear_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(linear_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(linear_out.dtype() == torch::kFloat32, "Input must be float32");
    
    // Output will be (batch_size,)
    auto output = torch::empty({1024}, linear_out.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_postprocess_launcher(
        linear_out.data_ptr<float>(),
        output.data_ptr<float>(),
        stream);
    
    return output;
}

void register_fused_postprocess(pybind11::module& m) {
    m.def("fused_postprocess_forward", 
          &fused_postprocess_forward, 
          "Fused operation for avgpool + gelu + scale + max");
}

REGISTER_BINDING(fused_postprocess, register_fused_postprocess);