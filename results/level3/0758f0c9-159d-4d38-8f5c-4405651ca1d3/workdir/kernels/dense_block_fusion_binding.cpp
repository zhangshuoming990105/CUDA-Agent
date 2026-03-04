#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void dense_block_fusion_launcher(float* output, 
                                             const float* x, 
                                             const float* x_new, 
                                             int batch_size, 
                                             int x_channels, 
                                             int new_channels, 
                                             int height, 
                                             int width, 
                                             cudaStream_t stream);

torch::Tensor dense_block_fusion_forward(torch::Tensor x, torch::Tensor x_new) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(x_new.is_cuda(), "x_new must be a CUDA tensor");
    TORCH_CHECK(x_new.is_contiguous(), "x_new must be contiguous");
    TORCH_CHECK(x_new.dtype() == torch::kFloat32, "x_new must be float32");

    auto output_channels = x.size(1) + x_new.size(1);
    auto output = torch::empty({x.size(0), output_channels, x.size(2), x.size(3)}, x.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    dense_block_fusion_launcher(
        output.data_ptr<float>(),
        x.data_ptr<float>(),
        x_new.data_ptr<float>(),
        x.size(0),
        x.size(1),
        x_new.size(1),
        x.size(2),
        x.size(3),
        stream
    );

    return output;
}

void register_dense_block_fusion(pybind11::module& m) {
    m.def("dense_block_fusion_forward", &dense_block_fusion_forward, 
          "Dense block fusion forward",
          py::arg("x"), py::arg("x_new"));
}

REGISTER_BINDING(dense_block_fusion, register_dense_block_fusion);
