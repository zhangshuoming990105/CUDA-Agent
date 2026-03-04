#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_groupnorm_mean_launcher(float* output, const float* input, 
                                               const float* gn_gamma, const float* gn_beta,
                                               int batch_size, int channels, 
                                               int D, int H, int W, int num_groups,
                                               cudaStream_t stream);

torch::Tensor fused_groupnorm_mean_forward(torch::Tensor input,
                                          torch::Tensor gn_gamma,
                                          torch::Tensor gn_beta,
                                          int batch_size,
                                          int channels,
                                          int D,
                                          int H,
                                          int W,
                                          int num_groups) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(gn_gamma.is_cuda() && gn_gamma.dtype() == torch::kFloat32);
    TORCH_CHECK(gn_beta.is_cuda() && gn_beta.dtype() == torch::kFloat32);
    
    auto output = torch::empty({batch_size}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_groupnorm_mean_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        gn_gamma.data_ptr<float>(),
        gn_beta.data_ptr<float>(),
        batch_size,
        channels,
        D,
        H,
        W,
        num_groups,
        stream
    );
    
    return output;
}

void register_fused_groupnorm_mean(pybind11::module& m) {
    m.def("fused_groupnorm_mean_forward", &fused_groupnorm_mean_forward,
          "Fused GroupNorm + Mean reduction forward",
          py::arg("input"),
          py::arg("gn_gamma"),
          py::arg("gn_beta"),
          py::arg("batch_size"),
          py::arg("channels"),
          py::arg("D"),
          py::arg("H"),
          py::arg("W"),
          py::arg("num_groups"));
}

REGISTER_BINDING(fused_groupnorm_mean, register_fused_groupnorm_mean);
