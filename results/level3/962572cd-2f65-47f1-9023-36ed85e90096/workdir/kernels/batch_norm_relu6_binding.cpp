#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void batch_norm_relu6_launcher(float* output, const float* input, 
                                          const float* weight, const float* bias, 
                                          const float* running_mean, const float* running_var, 
                                          float eps, int batch_size, int channels, 
                                          int height, int width, cudaStream_t stream);

extern "C" void batch_norm_launcher(float* output, const float* input, 
                                    const float* weight, const float* bias, 
                                    const float* running_mean, const float* running_var, 
                                    float eps, int batch_size, int channels, 
                                    int height, int width, cudaStream_t stream);

torch::Tensor batch_norm_relu6_forward(torch::Tensor input, torch::Tensor weight,
                                        torch::Tensor bias, torch::Tensor running_mean,
                                        torch::Tensor running_var, float eps) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    batch_norm_relu6_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        batch_size,
        channels,
        height,
        width,
        stream
    );
    
    return output;
}

torch::Tensor batch_norm_forward(torch::Tensor input, torch::Tensor weight,
                                    torch::Tensor bias, torch::Tensor running_mean,
                                    torch::Tensor running_var, float eps) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    batch_norm_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        batch_size,
        channels,
        height,
        width,
        stream
    );
    
    return output;
}

void register_batch_norm_relu6(pybind11::module& m) {
    m.def("batch_norm_relu6_forward", &batch_norm_relu6_forward,
          "Batch norm + relu6 fusion",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
    
    m.def("batch_norm_forward", &batch_norm_forward,
          "Batch norm",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
}

REGISTER_BINDING(batch_norm_relu6, register_batch_norm_relu6);
