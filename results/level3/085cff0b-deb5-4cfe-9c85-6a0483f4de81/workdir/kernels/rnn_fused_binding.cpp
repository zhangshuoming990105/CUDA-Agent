
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void rnn_fused_forward_launcher(
    const float* x,
    const float* h0,
    float* output,
    const float* w_i2h,
    const float* b_i2h,
    const float* w_h2o,
    const float* b_h2o,
    cudaStream_t stream
);

torch::Tensor rnn_fused_forward(
    torch::Tensor x,
    torch::Tensor h0,
    torch::Tensor output,
    torch::Tensor w_i2h,
    torch::Tensor b_i2h,
    torch::Tensor w_h2o,
    torch::Tensor b_h2o
) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input x must be a CUDA tensor");
    TORCH_CHECK(h0.is_cuda(), "Input h0 must be a CUDA tensor");
    TORCH_CHECK(output.is_cuda(), "Output must be a CUDA tensor");
    TORCH_CHECK(w_i2h.is_cuda(), "Weight w_i2h must be a CUDA tensor");
    TORCH_CHECK(b_i2h.is_cuda(), "Bias b_i2h must be a CUDA tensor");
    TORCH_CHECK(w_h2o.is_cuda(), "Weight w_h2o must be a CUDA tensor");
    TORCH_CHECK(b_h2o.is_cuda(), "Bias b_h2o must be a CUDA tensor");
    
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(h0.dtype() == torch::kFloat32, "h0 must be float32");
    TORCH_CHECK(output.dtype() == torch::kFloat32, "output must be float32");
    TORCH_CHECK(w_i2h.dtype() == torch::kFloat32, "w_i2h must be float32");
    TORCH_CHECK(b_i2h.dtype() == torch::kFloat32, "b_i2h must be float32");
    TORCH_CHECK(w_h2o.dtype() == torch::kFloat32, "w_h2o must be float32");
    TORCH_CHECK(b_h2o.dtype() == torch::kFloat32, "b_h2o must be float32");
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    rnn_fused_forward_launcher(
        x.data_ptr<float>(),
        h0.data_ptr<float>(),
        output.data_ptr<float>(),
        w_i2h.data_ptr<float>(),
        b_i2h.data_ptr<float>(),
        w_h2o.data_ptr<float>(),
        b_h2o.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_rnn_fused(pybind11::module& m) {
    m.def("rnn_fused_forward", &rnn_fused_forward,
          "Fused RNN forward pass",
          py::arg("x"),
          py::arg("h0"),
          py::arg("output"),
          py::arg("w_i2h"),
          py::arg("b_i2h"),
          py::arg("w_h2o"),
          py::arg("b_h2o"));
}

REGISTER_BINDING(rnn_fused, register_rnn_fused);
