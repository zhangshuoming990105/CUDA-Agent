__global__ void lower_tril_mask_kernel(float* C) {
    const int N = 4096;
    int idx = blockIdx.x * 256 + threadIdx.x;

    if (idx < N * N) {
        int row = idx / N;
        int col = idx % N;
        if (col > row) {
            C[idx] = 0.0f;
        }
    }
}

extern "C" void lower_tril_mask_launcher(float* C, cudaStream_t stream) {
    int blocks = (4096 * 4096 + 256 - 1) / 256;
    lower_tril_mask_kernel<<<blocks, 256, 0, stream>>>(C);
}