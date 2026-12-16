#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "device_buffer.hpp"
#include "image_io.hpp"

// Welche GPU-Kernel die Pipeline nutzt. Optimized nimmt für jede Stufe die optimierte
// Version, sobald es sie gibt, sonst die naive (Task 3 wird Schritt für Schritt umgesetzt).
enum class Variant { Naive, Optimized };

// "naive" / "optimized"
const char* variantName(Variant v);

// Text -> Variant. false bei unbekanntem Namen.
bool parseVariant(const std::string& text, Variant& v);

// true, wenn mindestens eine CUDA-fähige GPU gefunden wird.
bool hasCudaDevice();

// Die GPU-Pipeline: hält alle Device-Puffer und führt die Stufen einzeln aus.
//
//   upload -> gauss -+-> sobel ---------------------------> download (edges)
//                    |
//                    +-> histogram -> computeLut -> applyLut -> download (display)
//
// Alle Puffer werden im Konstruktor einmal angelegt. So taucht cudaMalloc in keiner
// Messung auf, und run, bench, profile und verify nutzen denselben Ablauf.
class GpuPipeline {
public:
    GpuPipeline(int width, int height, Variant variant);

    int     width()     const { return width_; }
    int     height()    const { return height_; }
    size_t  numPixels() const { return static_cast<size_t>(width_) * height_; }
    Variant variant()   const { return variant_; }

    // Die einzelnen Schritte. Kernel-Starts sind asynchron: gauss, sobel, histogram und
    // applyLut kehren sofort zurück. upload, computeLut und download warten, bis die GPU
    // fertig ist, weil cudaMemcpy synchronisiert.
    void upload(const Image16& raw);                  // H2D: Rohbild
    void gauss();                                     // raw      -> filtered
    void sobel();                                     // filtered -> edges
    void histogram();                                 // filtered -> hist (inkl. cudaMemset)
    void computeLut();                                // D2H hist, buildLut (CPU), H2D lut
    void applyLut();                                  // filtered -> display
    void download(Image16& edges, Image8& display);   // D2H: beide Ausgaben

    // Alle Schritte nacheinander, von upload bis download.
    void run(const Image16& raw, Image16& edges, Image8& display);

private:
    int     width_;
    int     height_;
    Variant variant_;

    DeviceBuffer<uint16_t> raw_, filtered_, edges_;
    DeviceBuffer<uint32_t> hist_;
    DeviceBuffer<uint8_t>  lut_, display_;
    DeviceBuffer<float>    gaussWeights_;   // naiv: 25 Gewichte im Global Memory
    DeviceBuffer<float>    gaussTmp_;       // optimiert: Zwischenergebnis des separierbaren Gauß

    std::vector<uint32_t> hostHist_;   // Histogramm auf der CPU, ebenfalls nur einmal angelegt
};
