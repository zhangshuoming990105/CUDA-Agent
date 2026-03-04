#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_process_launcher(const float* conv_out, const float* bias, float* output, cudaStream_t stream);

torch::Tensor fused_post_process_forward(torch::Tensor conv_out, torch::Tensor bias) {
    // Input validation
    TORCH_CHECK(conv_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(conv_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.numel() == 1, "Bias must have exactly one element");
    
    // Output shape: (16, 1, 1, 256)
    auto output = torch::empty({16, 1, 1, 256}, conv_out.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_post_process_launcher(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_post_process(pybind11::module& m) {
    m.def("fused_post_process_forward", &fused_post_process_forward,
          "Fused post processing kernel",
          py::arg("conv_out"),
          py::arg("bias"));
}

REGISTER_BINDING(fused_post_process, register_fused_post_process);