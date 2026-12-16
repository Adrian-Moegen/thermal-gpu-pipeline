#include "kernels.hpp"

#include "cuda_check.hpp"
#include "pipeline_params.hpp"

namespace {

constexpr int kBlockX = 16;   
constexpr int kBlockY = 16;

dim3 grid2D(int width, int height)
{
    return dim3((width  + kBlockX - 1) / kBlockX,
                (height + kBlockY - 1) / kBlockY);
}


// Gauß 5x5, separierbar

__constant__ float c_gauss1D[kGaussSize];


__global__ void gaussRowKernel(const uint16_t* in, float* tmp, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;   // erlaubt: kein __syncthreads() im Kernel

    const uint16_t* row = in + y * width;
    float sum = 0.0f;
#pragma unroll   // feste Länge 5: abrollen, damit k zur Compile-Zeit bekannt ist
    for (int k = 0; k < kGaussSize; ++k) {
        const int xx = min(max(x + k - kGaussRadius, 0), width - 1);   // Clamp-to-Edge
        sum += c_gauss1D[k] * static_cast<float>(row[xx]);
    }
    tmp[y * width + x] = sum;
}


__global__ void gaussColKernel(const float* tmp, uint16_t* out, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kGaussSize; ++k) {
        const int yy = min(max(y + k - kGaussRadius, 0), height - 1);
        sum += c_gauss1D[k] * tmp[yy * width + x];
    }
    out[y * width + x] = static_cast<uint16_t>(fminf(sum + 0.5f, 65535.0f));
}


// Sobel 3x3 mit Shared-Memory-Kachel


constexpr int kTileX = kBlockX + 2;   // 18
constexpr int kTileY = kBlockY + 2;   // 18


__global__ void sobelTiledKernel(const uint16_t* in, uint16_t* out, int width, int height)
{
    __shared__ uint16_t tile[kTileY][kTileX];


    const int x0 = blockIdx.x * kBlockX - 1;
    const int y0 = blockIdx.y * kBlockY - 1;


    const int tid = threadIdx.y * kBlockX + threadIdx.x;
    for (int i = tid; i < kTileX * kTileY; i += kBlockX * kBlockY) {
        const int tx = i % kTileX;
        const int ty = i / kTileX;
        const int gx = min(max(x0 + tx, 0), width - 1);
        const int gy = min(max(y0 + ty, 0), height - 1);
        tile[ty][tx] = in[gy * width + gx];
    }


    __syncthreads();

    const int x = blockIdx.x * kBlockX + threadIdx.x;
    const int y = blockIdx.y * kBlockY + threadIdx.y;
    if (x >= width || y >= height)
        return;


    const int cx = threadIdx.x + 1;
    const int cy = threadIdx.y + 1;

   
    const int tl = tile[cy - 1][cx - 1], tc = tile[cy - 1][cx], tr = tile[cy - 1][cx + 1];
    const int ml = tile[cy    ][cx - 1],                         mr = tile[cy    ][cx + 1];
    const int bl = tile[cy + 1][cx - 1], bc = tile[cy + 1][cx], br = tile[cy + 1][cx + 1];

    const int gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
    const int gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);

    const float fx = static_cast<float>(gx);
    const float fy = static_cast<float>(gy);
    const float magnitude = sqrtf(fx * fx + fy * fy) * kSobelScale;
    out[y * width + x] = static_cast<uint16_t>(fminf(magnitude + 0.5f, 65535.0f));
}

// Histogramm, privatisiert

constexpr int kBlock1D = 256;   // 1D-Kernel (Histogramm, LUT): 256 Threads pro Block


int g_histGrid = 0;


__global__ void histogramSharedKernel(const uint16_t* in, uint32_t* hist, int n)
{
    __shared__ unsigned int s_hist[kHistBins];


    for (int b = threadIdx.x; b < kHistBins; b += blockDim.x)
        s_hist[b] = 0;
    __syncthreads();


    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&s_hist[in[i] >> kHistShift], 1u);
    __syncthreads();


    for (int b = threadIdx.x; b < kHistBins; b += blockDim.x) {
        const unsigned int count = s_hist[b];
        if (count != 0)
            atomicAdd(&hist[b], count);
    }
}

// LUT anwenden mit Shared Memory und Vektorzugriffen


int g_lutGrid = 0;


__global__ void lutSharedKernel(const uint16_t* in, uint8_t* out, const uint8_t* lut, int n)
{

    __shared__ uint32_t s_lutWords[kHistBins / 4];
    const uint8_t* s_lut = reinterpret_cast<const uint8_t*>(s_lutWords);

    const uint32_t* lutWords = reinterpret_cast<const uint32_t*>(lut);   // cudaMalloc: 256-Byte-ausgerichtet
    for (int w = threadIdx.x; w < kHistBins / 4; w += blockDim.x)
        s_lutWords[w] = lutWords[w];
    __syncthreads();


    const int numQuads = n / 4;
    const ushort4* in4  = reinterpret_cast<const ushort4*>(in);
    uchar4*        out4 = reinterpret_cast<uchar4*>(out);
    const int      first  = blockIdx.x * blockDim.x + threadIdx.x;
    const int      stride = gridDim.x * blockDim.x;
    for (int q = first; q < numQuads; q += stride) {
        const ushort4 v = in4[q];
        out4[q] = make_uchar4(s_lut[v.x >> kHistShift], s_lut[v.y >> kHistShift],
                              s_lut[v.z >> kHistShift], s_lut[v.w >> kHistShift]);
    }


    const int i = numQuads * 4 + first;
    if (i < n)
        out[i] = s_lut[in[i] >> kHistShift];
}

}

namespace optimized {

void init()
{

    CUDA_CHECK(cudaMemcpyToSymbol(c_gauss1D, kGauss1D, sizeof(kGauss1D)));

    int device = 0, numSMs = 0, blocksPerSM = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, histogramSharedKernel,
                                                             kBlock1D, 0));
    g_histGrid = blocksPerSM * numSMs;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, lutSharedKernel,
                                                             kBlock1D, 0));
    g_lutGrid = blocksPerSM * numSMs;
}

void gaussSeparable(const uint16_t* d_in, float* d_tmp, uint16_t* d_out, int width, int height)
{
    const dim3 grid = grid2D(width, height);
    const dim3 block(kBlockX, kBlockY);


    gaussRowKernel<<<grid, block>>>(d_in, d_tmp, width, height);
    CUDA_CHECK(cudaGetLastError());
    gaussColKernel<<<grid, block>>>(d_tmp, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

void sobelTiled(const uint16_t* d_in, uint16_t* d_out, int width, int height)
{
    sobelTiledKernel<<<grid2D(width, height), dim3(kBlockX, kBlockY)>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

void histogramShared(const uint16_t* d_in, uint32_t* d_hist, int numPixels)
{

    const int pixelBlocks = (numPixels + kBlock1D - 1) / kBlock1D;
    const int grid        = pixelBlocks < g_histGrid ? pixelBlocks : g_histGrid;

    CUDA_CHECK(cudaMemset(d_hist, 0, kHistBins * sizeof(uint32_t)));
    histogramSharedKernel<<<grid, kBlock1D>>>(d_in, d_hist, numPixels);
    CUDA_CHECK(cudaGetLastError());
}

void applyLutShared(const uint16_t* d_in, uint8_t* d_out, const uint8_t* d_lut, int numPixels)
{

    const int quadBlocks = (numPixels / 4 + kBlock1D - 1) / kBlock1D;
    int grid = quadBlocks < g_lutGrid ? quadBlocks : g_lutGrid;
    if (grid < 1)
        grid = 1;

    lutSharedKernel<<<grid, kBlock1D>>>(d_in, d_out, d_lut, numPixels);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace optimized
