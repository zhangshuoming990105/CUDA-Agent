#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_assignment_launcher(float* output, const float* assignment, const float* clusters2, int batch_size);

torch::Tensor fused_assignment_forward(torch::Tensor assignment, torch::Tensor clusters2, int batch_size) {
    TORCH_CHECK(assignment.is_cuda(), "Assignment must be a CUDA tensor");
    TORCH_CHECK(clusters2.is_cuda(), "Clusters2 must be a CUDA tensor");
    TORCH_CHECK(assignment.is_contiguous(), "Assignment must be contiguous");
    TORCH_CHECK(clusters2.is_contiguous(), "Clusters2 must be contiguous");
    TORCH_CHECK(assignment.dtype() == torch::kFloat32, "Assignment must be float32");
    TORCH_CHECK(clusters2.dtype() == torch::kFloat32, "Clusters2 must be float32");
    
    auto output = torch::empty({batch_size, 512, 32}, assignment.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_assignment_launcher(output.data_ptr<float>(), assignment.data_ptr<float>(), clusters2.data_ptr<float>(), batch_size);
    
    return output;
}

void register_fused_kernel(pybind11::module& m) {
    m.def("fused_assignment_forward", &fused_assignment_forward,
          "Fused assignment forward",
          py::arg("assignment"),
          py::arg("clusters2"),
          py::arg("batch_size"));
}

REGISTER_BINDING(fused_kernel, register_fused_kernel);
