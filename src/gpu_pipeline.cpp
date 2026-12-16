#include "gpu_pipeline.hpp"

#include <cstdio>
#include <cstdlib>

#include "cpu_reference.hpp"
#include "kernels.hpp"
#include "pipeline_params.hpp"

const char* variantName(Variant v)
{
    switch (v) {
    case Variant::Naive:     return "naive";
    case Variant::Optimized: return "optimized";
    }
    return "?";
}

bool parseVariant(const std::string& text, Variant& v)
{
    if (text == "naive") {
        v = Variant::Naive;
        return true;
    }
    if (text == "optimized") {
        v = Variant::Optimized;
        return true;
    }
    return false;
}

bool hasCudaDevice()
{
    // Ohne GPU oder ohne passenden Treiber liefert cudaGetDeviceCount einen Fehler
    // (z. B. cudaErrorNoDevice). Das Programm stürzt dabei nicht ab.
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

// Die Reihenfolge der Initialisierung folgt der Reihenfolge der Deklaration im Header:
// erst width_ und height_, dann die Puffer. numPixels() ist hier also schon gültig.
GpuPipeline::GpuPipeline(int width, int height, Variant variant)
    : width_(width), height_(height), variant_(variant),
      raw_(numPixels()), filtered_(numPixels()), edges_(numPixels()),
      hist_(kHistBins),
      lut_(kHistBins), display_(numPixels()),
      gaussWeights_(kGaussSize * kGaussSize),
      hostHist_(kHistBins)
{
    const auto w = gaussWeights2D();
    gaussWeights_.upload(w.data());

    if (variant_ == Variant::Optimized) {
        optimized::init();   // Gewichte in den __constant__-Speicher
        // float-Zwischenpuffer, 4 Byte pro Pixel. Nur für diese Variante, bei 4K sind das 33 MB.
        gaussTmp_ = DeviceBuffer<float>(numPixels());
    }
}

void GpuPipeline::upload(const Image16& raw)
{
    if (raw.width != width_ || raw.height != height_) {
        std::fprintf(stderr, "Fehler: Bild %dx%d passt nicht zur Pipeline %dx%d\n",
                     raw.width, raw.height, width_, height_);
        std::exit(1);
    }
    raw_.upload(raw.data.data());
}

void GpuPipeline::gauss()
{
    if (variant_ == Variant::Optimized)
        optimized::gaussSeparable(raw_.get(), gaussTmp_.get(), filtered_.get(), width_, height_);
    else
        naive::gauss5x5(raw_.get(), filtered_.get(), gaussWeights_.get(), width_, height_);
}

void GpuPipeline::sobel()
{
    if (variant_ == Variant::Optimized)
        optimized::sobelTiled(filtered_.get(), edges_.get(), width_, height_);
    else
        naive::sobel(filtered_.get(), edges_.get(), width_, height_);
}

void GpuPipeline::histogram()
{
    const int n = static_cast<int>(numPixels());
    if (variant_ == Variant::Optimized)
        optimized::histogramShared(filtered_.get(), hist_.get(), n);
    else
        naive::histogramGlobalAtomic(filtered_.get(), hist_.get(), n);
}

void GpuPipeline::computeLut()
{
    // Die CDF hat nur 4096 Werte. Die laufende Summe ist auf der CPU trivial; auf der
    // GPU bräuchte man dafür einen Scan-Algorithmus. Die Transfers sind winzig
    // (16 KB herunter, 4 KB hinauf).
    hist_.download(hostHist_.data());                                    // D2H, wartet auf den Kernel
    const std::vector<uint8_t> lut = buildLut(hostHist_, numPixels());   // dieselbe Funktion wie die CPU-Pipeline
    lut_.upload(lut.data());                                             // H2D
}

void GpuPipeline::applyLut()
{
    const int n = static_cast<int>(numPixels());
    if (variant_ == Variant::Optimized)
        optimized::applyLutShared(filtered_.get(), display_.get(), lut_.get(), n);
    else
        naive::applyLut(filtered_.get(), display_.get(), lut_.get(), n);
}

void GpuPipeline::download(Image16& edges, Image8& display)
{
    edges.width    = width_;
    edges.height   = height_;
    edges.data.resize(numPixels());
    display.width  = width_;
    display.height = height_;
    display.data.resize(numPixels());

    edges_.download(edges.data.data());
    display_.download(display.data.data());
}

void GpuPipeline::run(const Image16& raw, Image16& edges, Image8& display)
{
    upload(raw);
    gauss();
    sobel();
    histogram();
    computeLut();
    applyLut();
    download(edges, display);
}
