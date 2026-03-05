
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_batchnorm_avgpool_v3_launcher(const float* input,
                                                    const float* weight,
                                                    const float* bias,
                                                    const float* running_mean,
                                                    const float* running_var,
                                                    const float eps,
                                                    float* output,
                                                    cudaStream_t stream);

torch::Tensor fused_batchnorm_avgpool_v3_forward(torch::Tensor input,
                                                 torch::Tensor weight,
                                                 torch::Tensor bias,
                                                 torch::Tensor running_mean,
                                                 torch::Tensor running_var,
                                                 float eps) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32);
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32);
    TORCH_CHECK(running_mean.is_cuda() && running_mean.scalar_type() == torch::kFloat32);
    TORCH_CHECK(running_var.is_cuda() && running_var.scalar_type() == torch::kFloat32);
    
    auto output = torch::empty({64, 16, 15, 15, 15}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_batchnorm_avgpool_v3_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_batchnorm_avgpool_v3(pybind11::module& m) {
    m.def("fused_batchnorm_avgpool_v3_forward", &fused_batchnorm_avgpool_v3_forward,
          "Fused BatchNorm3D + AvgPool3D (version 3)",
          py::arg("input"), py::arg("weight"), py::arg("bias"),
          py::arg("running_mean"), py::arg("running_var"), py::arg("eps"));
}

REGISTER_BINDING(fused_batchnorm_avgpool_v3, register_fused_batchnorm_avgpool_v3);
