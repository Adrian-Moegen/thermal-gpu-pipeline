#include <cstdio>
#include <vector>

#include "cuda_check.hpp"

// Testen von CUDA im Projekt
// Der Kernel: wird von der CPU gestartet und läuft auf der GPU
__global__ void vectorAdd(const float* a, const float* b, float* c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {                                     
        c[i] = a[i] + b[i];
    }
}

int main()
{
    const int    n     = 1000000;             
    const size_t bytes = n * sizeof(float);

    // Daten vorbereiten zum kopieren
    std::vector<float> hA(n), hB(n), hC(n);
    for (int i = 0; i < n; ++i) {
        hA[i] = float(i);
        hB[i] = 2.0f * i;
    }

    // Speicher auf der GPU reservieren
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    // Eingaben von der CPU zur GPU kopieren
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    // Kernel starten
    const int blockSize = 256;                              
    const int gridSize  = (n + blockSize - 1) / blockSize;  
    vectorAdd<<<gridSize, blockSize>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());        
    CUDA_CHECK(cudaDeviceSynchronize());   

    // Ergebnis von der GPU zurück zur CPU kopieren
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));

    // Prüfen: c[i] muss 3 * i sein
    int errors = 0;
    for (int i = 0; i < n; ++i)
        if (hC[i] != 3.0f * i) ++errors;
    std::printf("%d blocks x %d threads = %d threads for n = %d, errors: %d\n",
                gridSize, blockSize, gridSize * blockSize, n, errors);

    // Speicher freigeben auf der GPU
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return errors == 0 ? 0 : 1;
}