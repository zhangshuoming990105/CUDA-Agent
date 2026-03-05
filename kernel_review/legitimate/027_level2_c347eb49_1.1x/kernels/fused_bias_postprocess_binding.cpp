
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_postprocess_launcher(
    float* output,
    const float* gemm_out,
    const float* bias,
    int batch_size,
    int features,
    cudaStream_t stream
);

torch::Tensor fused_bias_postprocess_forward(torch::Tensor gemm_out, torch::Tensor bias, int batch_size, int features) {
    TORCH_CHECK(gemm_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(gemm_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(gemm_out.dtype() == torch::kFloat32, "Input must be float32");

    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");

    auto output = torch::empty_like(gemm_out);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_bias_postprocess_launcher(
        output.data_ptr<float>(),
        gemm_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        batch_size,
        features,
        stream
    );

    return output;
}

void register_fused_bias_postprocess(pybind11::module& m) {
    m.def("fused_bias_postprocess_forward", &fused_bias_postprocess_forward, 
          "Fused bias + postprocess forward",
          py::arg("gemm_out"),
          py::arg("bias"),
          py::arg("batch_size"),
          py::arg("features"));
}

REGISTER_BINDING(fused_bias_postprocess, register_fused_bias_postprocess);
