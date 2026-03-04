#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void gru_gates_launcher(float* output, const float* x, const float* h_prev, const float* weight_ih, const float* bias_ih, const float* weight_hh, const float* bias_hh, int input_size);

torch::Tensor gru_gates_forward(torch::Tensor x, torch::Tensor h_prev, torch::Tensor weight_ih, torch::Tensor bias_ih, torch::Tensor weight_hh, torch::Tensor bias_hh) {
    TORCH_CHECK(x.is_cuda(), "Input x must be a CUDA tensor");
    TORCH_CHECK(h_prev.is_cuda(), "Input h_prev must be a CUDA tensor");
    TORCH_CHECK(weight_ih.is_cuda(), "Input weight_ih must be a CUDA tensor");
    TORCH_CHECK(bias_ih.is_cuda(), "Input bias_ih must be a CUDA tensor");
    TORCH_CHECK(weight_hh.is_cuda(), "Input weight_hh must be a CUDA tensor");
    TORCH_CHECK(bias_hh.is_cuda(), "Input bias_hh must be a CUDA tensor");
    
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input x must be float32");
    TORCH_CHECK(h_prev.dtype() == torch::kFloat32, "Input h_prev must be float32");
    TORCH_CHECK(weight_ih.dtype() == torch::kFloat32, "Input weight_ih must be float32");
    TORCH_CHECK(bias_ih.dtype() == torch::kFloat32, "Input bias_ih must be float32");
    TORCH_CHECK(weight_hh.dtype() == torch::kFloat32, "Input weight_hh must be float32");
    TORCH_CHECK(bias_hh.dtype() == torch::kFloat32, "Input bias_hh must be float32");
    
    int batch_size = x.size(0);
    int input_size = x.size(1);
    int hidden_size = h_prev.size(1);
    
    auto output = torch::empty({batch_size, 3 * hidden_size}, x.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    gru_gates_launcher(
        output.data_ptr<float>(),
        x.data_ptr<float>(),
        h_prev.data_ptr<float>(),
        weight_ih.data_ptr<float>(),
        bias_ih.data_ptr<float>(),
        weight_hh.data_ptr<float>(),
        bias_hh.data_ptr<float>(),
        input_size
    );
    
    return output;
}

void register_gru_gates(pybind11::module& m) {
    m.def("gru_gates_forward", &gru_gates_forward, "GRU gates forward",
          py::arg("x"), py::arg("h_prev"), py::arg("weight_ih"), py::arg("bias_ih"),
          py::arg("weight_hh"), py::arg("bias_hh"));
}

REGISTER_BINDING(gru_gates, register_gru_gates);
