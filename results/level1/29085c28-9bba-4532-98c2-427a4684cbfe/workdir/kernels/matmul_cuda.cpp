#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <sstream>

#define CHECK_CUBLAS(status) \
    do { \
        cublasStatus_t err = (status); \
        if (err != CUBLAS_STATUS_SUCCESS) { \
            std::stringstream ss; \
            ss << "cuBLAS error: " << err; \
            throw std::runtime_error(ss.str()); \
        } \
    } while(0)

extern "C" void matmul_cuda_forward(
    const float* A, const float* B, float* C,
    cudaStream_t stream) {

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    CHECK_CUBLAS(cublasSetStream(handle, stream));

    // Enable TF32
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int n = 4096;

    // C = A * B, where A, B, C are n x n matrices
    // cuBLAS expects: C = alpha * op(A) * op(B) + beta * C
    // So to compute A*B, we need op(A) = A, op(B) = B
    // Note: cuBLAS uses column-major order!
    // So for row-major A and B, we need to adjust the order
    CHECK_CUBLAS(cublasSgemm(
        handle,
        CUBLAS_OP_N,  // Transpose B? No, but since we're using column-major, this is actually row-major B
        CUBLAS_OP_N,  // Transpose A? No, same here
        n,            // Columns of C
        n,            // Rows of C
        n,            // Columns of A
        &alpha,       // Scaling factor for A*B
        B,            // B matrix (column-major for cuBLAS, which is row-major for us)
        n,            // Leading dimension of B
        A,            // A matrix (column-major for cuBLAS, which is row-major for us)
        n,            // Leading dimension of A
        &beta,        // Scaling factor for C
        C,            // C matrix (column-major for cuBLAS, which will be row-major for us)
        n             // Leading dimension of C
    ));

    CHECK_CUBLAS(cublasDestroy(handle));
}
