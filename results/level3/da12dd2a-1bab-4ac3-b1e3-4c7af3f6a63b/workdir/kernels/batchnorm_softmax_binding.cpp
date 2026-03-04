#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void batchnorm_forward_launcher(const float* assignment, 
                                          const float* weight, 
                                          const float* bias, 
                                          const float* running_mean, 
                                          const float* running_var, 
                                          float* output, 
                                          float eps, 
                                          cudaStream_t stream);

// PyTorch wrapper
torch::Tensor batchnorm_forward(torch::Tensor assignment, 
                                torch::Tensor weight, 
                                torch::Tensor bias, 
                                torch::Tensor running_mean, 
                                torch::Tensor running_var, 
                                float eps) {
    // Input validation
    TORCH_CHECK(assignment.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(assignment.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(assignment.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(assignment);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    batchnorm_forward_launcher(
        assignment.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        eps,
        stream
    );
    
    return output;
}

// Registration function
void register_batchnorm_softmax(pybind11::module& m) {
    m.def("batchnorm_forward", &batchnorm_forward, 
          "Batch norm forward pass",
          py::arg("assignment"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
}

// Auto-register
REGISTER_BINDING(batchnorm_softmax, register_batchnorm_softmax);
