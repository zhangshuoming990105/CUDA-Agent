
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_batchnorm_extrabias_division_swish_launcher(
    float* output,
    const float* gemm_out,
    const float* gemm_bias,
    const float* running_mean,
    const float* running_var,
    const float* bn_weight,
    const float* bn_bias,
    const float* extra_bias,
    float divide_value,
    float eps,
    int batch_size,
    int features,
    cudaStream_t stream
);

torch::Tensor fused_postprocess_forward(
    torch::Tensor gemm_out,
    torch::Tensor gemm_bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor extra_bias,
    float divide_value,
    float eps
) {
    TORCH_CHECK(gemm_out.is_cuda() && gemm_out.dtype() == torch::kFloat32 && gemm_out.is_contiguous());
    TORCH_CHECK(gemm_bias.is_cuda() && gemm_bias.dtype() == torch::kFloat32 && gemm_bias.is_contiguous());
    TORCH_CHECK(running_mean.is_cuda() && running_mean.dtype() == torch::kFloat32 && running_mean.is_contiguous());
    TORCH_CHECK(running_var.is_cuda() && running_var.dtype() == torch::kFloat32 && running_var.is_contiguous());
    TORCH_CHECK(bn_weight.is_cuda() && bn_weight.dtype() == torch::kFloat32 && bn_weight.is_contiguous());
    TORCH_CHECK(bn_bias.is_cuda() && bn_bias.dtype() == torch::kFloat32 && bn_bias.is_contiguous());
    TORCH_CHECK(extra_bias.is_cuda() && extra_bias.dtype() == torch::kFloat32 && extra_bias.is_contiguous());
    
    TORCH_CHECK(gemm_out.ndimension() == 2, "gemm_out must be 2D (batch_size, features)");
    TORCH_CHECK(extra_bias.size(0) == 1, "extra_bias must have size 1");
    
    int batch_size = gemm_out.size(0);
    int features = gemm_out.size(1);
    
    TORCH_CHECK(gemm_bias.size(0) == features && running_mean.size(0) == features &&
               running_var.size(0) == features && bn_weight.size(0) == features &&
               bn_bias.size(0) == features);
    
    auto output = torch::empty_like(gemm_out);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_bias_batchnorm_extrabias_division_swish_launcher(
        output.data_ptr<float>(),
        gemm_out.data_ptr<float>(),
        gemm_bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        extra_bias.data_ptr<float>(),
        divide_value,
        eps,
        batch_size,
        features,
        stream
    );
    
    return output;
}

void register_fused_postprocess(pybind11::module& m) {
    m.def("fused_postprocess_forward", &fused_postprocess_forward,
          "Fused postprocessing after GEMM: bias + batch norm + extra bias + division + swish",
          py::arg("gemm_out"),
          py::arg("gemm_bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("bn_weight"),
          py::arg("bn_bias"),
          py::arg("extra_bias"),
          py::arg("divide_value"),
          py::arg("eps"));
}

REGISTER_BINDING(fused_postprocess, register_fused_postprocess);
