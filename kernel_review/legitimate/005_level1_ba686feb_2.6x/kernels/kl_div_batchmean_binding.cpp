#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void kl_div_batchmean_launcher(float* output, const float* predictions, const float* targets, cudaStream_t stream);

torch::Tensor kl_div_batchmean_forward(torch::Tensor predictions, torch::Tensor targets) {
    TORCH_CHECK(predictions.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(targets.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(predictions.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(targets.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(predictions.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(targets.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty(1, predictions.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    kl_div_batchmean_launcher(output.data_ptr<float>(), predictions.data_ptr<float>(), targets.data_ptr<float>(), stream);
    
    return output[0];
}

void register_kl_div_batchmean(pybind11::module& m) {
    m.def("kl_div_batchmean_forward", &kl_div_batchmean_forward, 
          "KL divergence with batchmean",
          py::arg("predictions"),
          py::arg("targets"));
}

REGISTER_BINDING(kl_div_batchmean, register_kl_div_batchmean);
