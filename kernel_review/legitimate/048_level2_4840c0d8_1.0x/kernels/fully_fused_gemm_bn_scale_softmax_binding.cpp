#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fully_fused_gemm_bn_scale_softmax_launcher(
    const float* gemm_out,  // Output of matrix multiplication (without bias)
    const float* gemm_bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* running_mean,
    const float* running_var,
    const float* scale,
    const float eps,
    float* output,
    cudaStream_t stream);

torch::Tensor fully_fused_gemm_bn_scale_softmax_forward(
    torch::Tensor gemm_out,  // Output of matrix multiplication (without bias)
    torch::Tensor gemm_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor scale,
    float eps) {
    
    // Input validation
    TORCH_CHECK(gemm_out.is_cuda(), "gemm_out must be a CUDA tensor");
    TORCH_CHECK(gemm_bias.is_cuda(), "gemm_bias must be a CUDA tensor");
    TORCH_CHECK(bn_weight.is_cuda(), "bn_weight must be a CUDA tensor");
    TORCH_CHECK(bn_bias.is_cuda(), "bn_bias must be a CUDA tensor");
    TORCH_CHECK(running_mean.is_cuda(), "running_mean must be a CUDA tensor");
    TORCH_CHECK(running_var.is_cuda(), "running_var must be a CUDA tensor");
    TORCH_CHECK(scale.is_cuda(), "scale must be a CUDA tensor");
    
    TORCH_CHECK(gemm_out.is_contiguous(), "gemm_out must be contiguous");
    TORCH_CHECK(gemm_bias.is_contiguous(), "gemm_bias must be contiguous");
    TORCH_CHECK(bn_weight.is_contiguous(), "bn_weight must be contiguous");
    TORCH_CHECK(bn_bias.is_contiguous(), "bn_bias must be contiguous");
    TORCH_CHECK(running_mean.is_contiguous(), "running_mean must be contiguous");
    TORCH_CHECK(running_var.is_contiguous(), "running_var must be contiguous");
    TORCH_CHECK(scale.is_contiguous(), "scale must be contiguous");
    
    TORCH_CHECK(gemm_out.dtype() == torch::kFloat32, "gemm_out must be float32");
    TORCH_CHECK(gemm_bias.dtype() == torch::kFloat32, "gemm_bias must be float32");
    TORCH_CHECK(bn_weight.dtype() == torch::kFloat32, "bn_weight must be float32");
    TORCH_CHECK(bn_bias.dtype() == torch::kFloat32, "bn_bias must be float32");
    TORCH_CHECK(running_mean.dtype() == torch::kFloat32, "running_mean must be float32");
    TORCH_CHECK(running_var.dtype() == torch::kFloat32, "running_var must be float32");
    TORCH_CHECK(scale.dtype() == torch::kFloat32, "scale must be float32");
    
    auto output = torch::empty_like(gemm_out);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call the fused kernel
    fully_fused_gemm_bn_scale_softmax_launcher(
        gemm_out.data_ptr<float>(),
        gemm_bias.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        scale.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fully_fused_gemm_bn_scale_softmax(pybind11::module& m) {
    m.def("fully_fused_gemm_bn_scale_softmax_forward", &fully_fused_gemm_bn_scale_softmax_forward,
          "Fused Bias+BatchNorm+Scale+Softmax forward",
          py::arg("gemm_out"),
          py::arg("gemm_bias"),
          py::arg("bn_weight"),
          py::arg("bn_bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("scale"),
          py::arg("eps"));
}

REGISTER_BINDING(fully_fused_gemm_bn_scale_softmax, register_fully_fused_gemm_bn_scale_softmax);
