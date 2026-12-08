// Erste, bewusst einfache GPU-Versionen der Pipeline-Stufen
// Prinzip: ein Thread pro Pixel, keine besonderen Speichertricks oder Anpassungen

#include "kernels.hpp"

#include "cuda_check.hpp"
#include "pipeline_params.hpp"

namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;
constexpr int kBlock1D = 256;

// Grid für ein Bild so viele 16x16-Blöcke jeder Pixel bekommt einen Thread
dim3 grid2D(int width, int height)
{
    return dim3((width  + kBlockX - 1) / kBlockX,    // aufrunden
                (height + kBlockY - 1) / kBlockY);
}

// Grid für n Elemente am Stück (1D).
int grid1D(int n) { return (n + kBlock1D - 1) / kBlock1D; }


// Gauß 5x5 - Jeder Thread berechnet genau einen Ausgabepixel.
__global__ void gaussNaiveKernel(const uint16_t* in, uint16_t* out, const float* weights,
                                 int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;   // Spalte
    const int y = blockIdx.y * blockDim.y + threadIdx.y;   // Zeile

    if (x >= width || y >= height)
        return;


    float sum = 0.0f;
    for (int dy = -kGaussRadius; dy <= kGaussRadius; ++dy) {
        const int yy = min(max(y + dy, 0), height - 1);   // Rand: Clamp-to-Edge
        for (int dx = -kGaussRadius; dx <= kGaussRadius; ++dx) {
            const int xx = min(max(x + dx, 0), width - 1);
            sum += weights[(dy + kGaussRadius) * kGaussSize + (dx + kGaussRadius)] *
                   static_cast<float>(in[yy * width + xx]);
        }
    }
    out[y * width + x] = static_cast<uint16_t>(fminf(sum + 0.5f, 65535.0f));
}

// Sobel 3x3 Aufbau wie beim Gauß, nur mit 3x3-Nachbarschaft und festen Gewichten.
__global__ void sobelNaiveKernel(const uint16_t* in, uint16_t* out, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;


    const int xm = max(x - 1, 0), xp = min(x + 1, width - 1);
    const int ym = max(y - 1, 0), yp = min(y + 1, height - 1);

    const int tl = in[ym * width + xm], tc = in[ym * width + x], tr = in[ym * width + xp];
    const int ml = in[y  * width + xm],                          mr = in[y  * width + xp];
    const int bl = in[yp * width + xm], bc = in[yp * width + x], br = in[yp * width + xp];


    const int gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);   
    const int gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);   


    const float fx = static_cast<float>(gx);
    const float fy = static_cast<float>(gy);
    const float magnitude = sqrtf(fx * fx + fy * fy) * kSobelScale;
    out[y * width + x] = static_cast<uint16_t>(fminf(magnitude + 0.5f, 65535.0f));
}


// Histogramm - falsche Version
__global__ void histogramRacyKernel(const uint16_t* in, uint32_t* hist, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // 1D: ein Thread pro Pixel
    if (i >= n)
        return;
    hist[in[i] >> kHistShift]++;
}


__global__ void histogramGlobalAtomicKernel(const uint16_t* in, uint32_t* hist, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    atomicAdd(&hist[in[i] >> kHistShift], 1u);   // uint32_t = unsigned int
}


// LUT anwenden (16 -> 8 Bit)
__global__ void lutNaiveKernel(const uint16_t* in, uint8_t* out, const uint8_t* lut, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    out[i] = lut[in[i] >> kHistShift];
}

} // namespace

namespace naive {

void gauss5x5(const uint16_t* d_in, uint16_t* d_out, const float* d_weights,
              int width, int height)
{
    gaussNaiveKernel<<<grid2D(width, height), dim3(kBlockX, kBlockY)>>>(
        d_in, d_out, d_weights, width, height);
    CUDA_CHECK(cudaGetLastError());   // Fehler beim Start?
}

void sobel(const uint16_t* d_in, uint16_t* d_out, int width, int height)
{
    sobelNaiveKernel<<<grid2D(width, height), dim3(kBlockX, kBlockY)>>>(
        d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

void histogramRacy(const uint16_t* d_in, uint32_t* d_hist, int numPixels)
{

    CUDA_CHECK(cudaMemset(d_hist, 0, kHistBins * sizeof(uint32_t)));
    histogramRacyKernel<<<grid1D(numPixels), kBlock1D>>>(d_in, d_hist, numPixels);
    CUDA_CHECK(cudaGetLastError());
}

void histogramGlobalAtomic(const uint16_t* d_in, uint32_t* d_hist, int numPixels)
{
    CUDA_CHECK(cudaMemset(d_hist, 0, kHistBins * sizeof(uint32_t)));
    histogramGlobalAtomicKernel<<<grid1D(numPixels), kBlock1D>>>(d_in, d_hist, numPixels);
    CUDA_CHECK(cudaGetLastError());
}

void applyLut(const uint16_t* d_in, uint8_t* d_out, const uint8_t* d_lut, int numPixels)
{
    lutNaiveKernel<<<grid1D(numPixels), kBlock1D>>>(d_in, d_out, d_lut, numPixels);
    CUDA_CHECK(cudaGetLastError());
}

}
