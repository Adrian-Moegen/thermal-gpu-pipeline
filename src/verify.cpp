#include "verify.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "cpu_reference.hpp"
#include "device_buffer.hpp"
#include "gpu_pipeline.hpp"
#include "image_compare.hpp"
#include "kernels.hpp"
#include "pipeline_params.hpp"
#include "test_image.hpp"

// Hinweis: Die Konsolenausgaben sind bewusst ohne Umlaute. Die Windows-Konsole
// zeigt UTF-8-Text sonst als Zeichensalat an.

namespace {

// ---------------------------------------------------------------------------
// Hilfsfunktionen
// ---------------------------------------------------------------------------

bool reportCompare(const char* name, int width, int height, const CompareResult& r, int tolerance)
{
    const bool ok = r.maxDiff <= tolerance;
    std::printf("[verify] %-17s %5dx%-5d  max diff %d   abweichend %-8zu",
                name, width, height, r.maxDiff, r.numDiff);
    if (!ok)
        std::printf(" (erste bei x=%d, y=%d)", r.firstX, r.firstY);
    std::printf(" %s\n", ok ? "OK" : "FEHLER");
    return ok;
}

bool reportCheck(const char* name, bool ok)
{
    std::printf("[verify] %-64s %s\n", name, ok ? "OK" : "FEHLER");
    return ok;
}

Image16 makeConstantImage(int width, int height, uint16_t value)
{
    Image16 img;
    img.width  = width;
    img.height = height;
    img.data.assign(static_cast<size_t>(width) * height, value);
    return img;
}

// Links von edgeX der Wert left, ab edgeX der Wert right.
Image16 makeVerticalEdge(int width, int height, int edgeX, uint16_t left, uint16_t right)
{
    Image16 img = makeConstantImage(width, height, left);
    for (int y = 0; y < height; ++y)
        for (int x = edgeX; x < width; ++x)
            img.at(x, y) = right;
    return img;
}

// Erwartetes Sobel-Ergebnis für makeVerticalEdge(..., 0, 40000): Nur die beiden
// Spalten direkt an der Kante sehen einen Unterschied:
// gx = (1 + 2 + 1) * 40000 = 160000, gy = 0, Betrag / 8 = 20000. Sonst überall 0.
bool isVerticalEdgeSobel(const Image16& sobel, int edgeX)
{
    for (int y = 0; y < sobel.height; ++y) {
        for (int x = 0; x < sobel.width; ++x) {
            const uint16_t expected = (x == edgeX - 1 || x == edgeX) ? 20000 : 0;
            if (sobel.at(x, y) != expected)
                return false;
        }
    }
    return true;
}

// Bild von der GPU holen. Img = Image16 oder Image8, T = passender Pixeltyp.
template <typename Img, typename T>
Img downloadImage(const DeviceBuffer<T>& d, int width, int height)
{
    Img img;
    img.width  = width;
    img.height = height;
    img.data.resize(d.size());
    d.download(img.data.data());   // cudaMemcpy wartet, bis der Kernel fertig ist
    return img;
}

std::vector<uint32_t> downloadHistogram(const DeviceBuffer<uint32_t>& d)
{
    std::vector<uint32_t> hist(d.size());
    d.download(hist.data());
    return hist;
}

// Eingabe für Sobel, Histogramm und LUT: das Gauß-Ergebnis der CPU. So bekommt die
// GPU genau dieselbe Eingabe wie die CPU-Referenz, und eine Abweichung im Gauß kann
// den Test der nächsten Stufe nicht verfälschen.
Image16 makeFilteredTestImage(int width, int height)
{
    return cpuGauss5x5(makeTestImage(width, height));
}

// ---------------------------------------------------------------------------
// Eigenschaftstests der CPU-Referenz. Die Referenz ist die "Wahrheit" für alle
// GPU-Tests, also muss sie selbst geprüft werden: mit Eingaben, deren richtiges
// Ergebnis man ohne Rechner kennt.
// ---------------------------------------------------------------------------

bool checkConstantImage()
{
    const uint16_t value = 30000;
    const Image16  img   = makeConstantImage(13, 9, value);
    const size_t   n     = img.data.size();

    const Image16 gauss = cpuGauss5x5(img);
    const Image16 sobel = cpuSobel(img);
    const auto    hist  = cpuHistogram(img);
    const auto    lut   = buildLut(hist, n);

    const bool gaussOk = gauss.data == img.data;   // Mittelwert eines konstanten Bildes
    const bool sobelOk = std::all_of(sobel.data.begin(), sobel.data.end(),
                                     [](uint16_t v) { return v == 0; });   // keine Kanten
    const bool histOk  = std::count_if(hist.begin(), hist.end(), [](uint32_t h) { return h != 0; }) == 1 &&
                         hist[value >> kHistShift] == n;
    const bool lutOk   = std::all_of(lut.begin(), lut.end(), [](uint8_t v) { return v == 0; });

    return reportCheck("konstantes Bild: Gauss = Bild, Sobel = 0, 1 Bin, LUT = 0",
                       gaussOk && sobelOk && histOk && lutOk);
}

bool checkVerticalEdge()
{
    const int     edgeX = 8;
    const Image16 img   = makeVerticalEdge(16, 8, edgeX, 0, 40000);
    return reportCheck("senkrechte Kante: Sobel nur an der Kante, Wert 20000",
                       isVerticalEdgeSobel(cpuSobel(img), edgeX));
}

bool checkEqualization()
{
    const Image16 img  = makeTestImage(64, 48);
    const size_t  n    = img.data.size();
    const auto    hist = cpuHistogram(img);
    const auto    lut  = buildLut(hist, n);

    const bool sumOk       = std::accumulate(hist.begin(), hist.end(), size_t{0}) == n;
    const bool monotonicOk = std::is_sorted(lut.begin(), lut.end());

    // erster belegter Bin -> 0, letzter belegter Bin -> 255
    int firstBin = -1, lastBin = -1;
    for (int b = 0; b < kHistBins; ++b) {
        if (hist[b] != 0) {
            if (firstBin < 0)
                firstBin = b;
            lastBin = b;
        }
    }
    const bool rangeOk = firstBin >= 0 && lut[firstBin] == 0 && lut[lastBin] == 255;

    return reportCheck("Histogrammausgleich: Summe = N, LUT monoton, 0 .. 255",
                       sumOk && monotonicOk && rangeOk);
}

// ---------------------------------------------------------------------------
// GPU gegen CPU, Stufe für Stufe (harte Prüfungen)
// ---------------------------------------------------------------------------

bool checkGaussNaive(int width, int height, const DeviceBuffer<float>& weights)
{
    const Image16 img = makeTestImage(width, height);
    const Image16 ref = cpuGauss5x5(img);

    DeviceBuffer<uint16_t> dIn(img.data.size());
    DeviceBuffer<uint16_t> dOut(img.data.size());
    dIn.upload(img.data.data());

    naive::gauss5x5(dIn.get(), dOut.get(), weights.get(), width, height);
    const Image16 gpu = downloadImage<Image16>(dOut, width, height);

    // Toleranz 1: Im Allgemeinen rechnet die GPU sum += w * v als FMA (fused multiply-add)
    // und rundet dabei einmal statt zweimal; an der Grenze x,5 kann die Rundung dann anders
    // ausfallen. Mit den Binomialgewichten (k/256) sind hier aber jedes Produkt und jede
    // Zwischensumme exakt als float darstellbar. Es wird nie gerundet, erwartet ist daher 0.
    return reportCompare("Gauss naiv", width, height, compareImages(ref, gpu), 1);
}

// Setzt voraus, dass optimized::init() gelaufen ist (Gewichte im __constant__-Speicher).
bool checkGaussSeparable(int width, int height)
{
    const Image16 img = makeTestImage(width, height);
    const Image16 ref = cpuGauss5x5(img);

    DeviceBuffer<uint16_t> dIn(img.data.size());
    DeviceBuffer<float>    dTmp(img.data.size());
    DeviceBuffer<uint16_t> dOut(img.data.size());
    dIn.upload(img.data.data());

    optimized::gaussSeparable(dIn.get(), dTmp.get(), dOut.get(), width, height);
    const Image16 gpu = downloadImage<Image16>(dOut, width, height);

    // Toleranz 1 wie beim naiven Gauß. Auch hier ist jedes Produkt und jede Zwischen-
    // summe exakt als float darstellbar (Begründung in kernels_optimized.cu), erwartet
    // ist also 0, obwohl die Summationsreihenfolge eine andere ist als auf der CPU.
    return reportCompare("Gauss separierbar", width, height, compareImages(ref, gpu), 1);
}

// Startet den Sobel-Kernel der gewählten Variante.
void runSobel(Variant variant, const uint16_t* d_in, uint16_t* d_out, int width, int height)
{
    if (variant == Variant::Optimized)
        optimized::sobelTiled(d_in, d_out, width, height);
    else
        naive::sobel(d_in, d_out, width, height);
}

bool checkSobel(int width, int height, Variant variant)
{
    const Image16 in  = makeFilteredTestImage(width, height);
    const Image16 ref = cpuSobel(in);

    DeviceBuffer<uint16_t> dIn(in.data.size());
    DeviceBuffer<uint16_t> dOut(in.data.size());
    dIn.upload(in.data.data());

    runSobel(variant, dIn.get(), dOut.get(), width, height);
    const Image16 gpu = downloadImage<Image16>(dOut, width, height);

    // Toleranz 1: gx und gy sind ganzzahlig und damit exakt. Danach kann die GPU
    // fx * fx + fy * fy als FMA rechnen (einmal runden statt zweimal). Ein anderes
    // letztes Bit vor sqrtf kann an der Grenze x,5 die Rundung kippen.
    const char* name = variant == Variant::Optimized ? "Sobel Kachel" : "Sobel naiv";
    return reportCompare(name, width, height, compareImages(ref, gpu), 1);
}

// Die Kante liegt genau an einer Blockgrenze (x = 16): Die Spalten 15 und 16 gehören zu
// verschiedenen Blöcken. Bei der Kachel kommt der Nachbar also aus dem geladenen Rand.
bool checkVerticalEdgeGpu(Variant variant)
{
    const int     width = 48, height = 40, edgeX = 16;
    const Image16 img   = makeVerticalEdge(width, height, edgeX, 0, 40000);

    DeviceBuffer<uint16_t> dIn(img.data.size());
    DeviceBuffer<uint16_t> dOut(img.data.size());
    dIn.upload(img.data.data());

    runSobel(variant, dIn.get(), dOut.get(), width, height);
    const Image16 gpu = downloadImage<Image16>(dOut, width, height);

    const char* name = variant == Variant::Optimized
                           ? "senkrechte Kante (GPU, Kachel): Sobel nur an der Kante, 20000"
                           : "senkrechte Kante (GPU, naiv): Sobel nur an der Kante, 20000";
    return reportCheck(name, isVerticalEdgeSobel(gpu, edgeX));
}

// Setzt bei Variant::Optimized voraus, dass optimized::init() gelaufen ist (Gridgröße).
bool checkHistogram(int width, int height, Variant variant)
{
    const Image16 in  = makeFilteredTestImage(width, height);
    const size_t  n   = in.data.size();
    const auto    ref = cpuHistogram(in);

    DeviceBuffer<uint16_t> dIn(n);
    DeviceBuffer<uint32_t> dHist(kHistBins);
    dIn.upload(in.data.data());

    if (variant == Variant::Optimized)
        optimized::histogramShared(dIn.get(), dHist.get(), static_cast<int>(n));
    else
        naive::histogramGlobalAtomic(dIn.get(), dHist.get(), static_cast<int>(n));
    const auto gpu = downloadHistogram(dHist);

    // Zählen ist ganzzahlig: Hier gibt es keine Rundung, also muss jeder Bin exakt stimmen.
    int  diffBins = 0;
    long maxDiff  = 0;
    for (int b = 0; b < kHistBins; ++b) {
        const long d = std::labs(static_cast<long>(gpu[b]) - static_cast<long>(ref[b]));
        if (d != 0)
            ++diffBins;
        maxDiff = std::max(maxDiff, d);
    }
    const size_t sum = std::accumulate(gpu.begin(), gpu.end(), size_t{0});
    const bool   ok  = diffBins == 0 && sum == n;

    const char* name = variant == Variant::Optimized ? "Histogramm privat" : "Histogramm atomic";
    std::printf("[verify] %-17s %5dx%-5d  max diff %ld   abweichend %d Bins, Summe %s  %s\n",
                name, width, height, maxDiff, diffBins,
                sum == n ? "= N" : "!= N", ok ? "OK" : "FEHLER");
    return ok;
}

// Setzt bei Variant::Optimized voraus, dass optimized::init() gelaufen ist (Gridgröße).
// Die Testgrößen decken den Rest der 4er-Gruppen ab: 1001x777 = 777.777 Pixel (Rest 1),
// 7x5 = 35 Pixel (Rest 3).
bool checkApplyLut(int width, int height, Variant variant)
{
    const Image16 in  = makeFilteredTestImage(width, height);
    const size_t  n   = in.data.size();
    const auto    lut = buildLut(cpuHistogram(in), n);
    const Image8  ref = cpuApplyLut(in, lut);

    DeviceBuffer<uint16_t> dIn(n);
    DeviceBuffer<uint8_t>  dLut(kHistBins);
    DeviceBuffer<uint8_t>  dOut(n);
    dIn.upload(in.data.data());
    dLut.upload(lut.data());

    if (variant == Variant::Optimized)
        optimized::applyLutShared(dIn.get(), dOut.get(), dLut.get(), static_cast<int>(n));
    else
        naive::applyLut(dIn.get(), dOut.get(), dLut.get(), static_cast<int>(n));
    const Image8 gpu = downloadImage<Image8>(dOut, width, height);

    // Reines Nachschlagen in einer Tabelle, keine Rechnung: Toleranz 0.
    const char* name = variant == Variant::Optimized ? "LUT shared" : "LUT naiv";
    return reportCompare(name, width, height, compareImages(ref, gpu), 0);
}

// ---------------------------------------------------------------------------
// Nur zur Info (beeinflussen das Ergebnis von verify nicht)
// ---------------------------------------------------------------------------

// Der Kernel ohne Atomics ist absichtlich falsch. Er läuft zweimal, damit sichtbar
// wird, dass das Ergebnis jedes Mal anders ausfällt.
void infoHistogramRacy(int width, int height)
{
    const Image16 in  = makeFilteredTestImage(width, height);
    const size_t  n   = in.data.size();
    const auto    ref = cpuHistogram(in);
    const int usedBins = static_cast<int>(std::count_if(ref.begin(), ref.end(),
                                                        [](uint32_t h) { return h != 0; }));

    DeviceBuffer<uint16_t> dIn(n);
    DeviceBuffer<uint32_t> dHist(kHistBins);
    dIn.upload(in.data.data());

    std::printf("Histogramm ohne Atomics, %dx%d (absichtlich falsch, nur zur Info)\n", width, height);
    for (int run = 1; run <= 2; ++run) {
        naive::histogramRacy(dIn.get(), dHist.get(), static_cast<int>(n));
        const auto gpu = downloadHistogram(dHist);

        const size_t sum = std::accumulate(gpu.begin(), gpu.end(), size_t{0});
        int wrongBins = 0;
        for (int b = 0; b < kHistBins; ++b)
            if (gpu[b] != ref[b])
                ++wrongBins;
        const double lostPercent = 100.0 * static_cast<double>(n - sum) / static_cast<double>(n);

        std::printf("[info]   Lauf %d: Summe %7zu statt %zu (%.1f %% verloren), "
                    "%d von %d belegten Bins falsch\n",
                    run, sum, n, lostPercent, wrongBins, usedBins);
    }
}

// GPU-Pipeline auf dem Rohbild gegen CPU-Pipeline auf dem Rohbild. Nur eine Statistik,
// keine harte Grenze: +-1 im Gauß kann einen Pixel in den Nachbar-Bin schieben, und
// dann ändert sich sein Anzeigewert um mehrere Stufen. Die harten Prüfungen sind die
// Tests der einzelnen Stufen oben.
void infoEndToEnd(int width, int height, Variant variant)
{
    const Image16 raw = makeTestImage(width, height);

    const Image16 filtered   = cpuGauss5x5(raw);
    const Image16 edgesCpu   = cpuSobel(filtered);
    const Image8  displayCpu = cpuEqualize(filtered);

    GpuPipeline pipe(width, height, variant);
    Image16     edgesGpu;
    Image8      displayGpu;
    pipe.run(raw, edgesGpu, displayGpu);

    const CompareResult e = compareImages(edgesCpu, edgesGpu);
    const CompareResult d = compareImages(displayCpu, displayGpu);
    std::printf("[info]   %-9s Kantenbild   %5dx%-5d  max diff %d   abweichend %zu (%.3f %%)\n",
                variantName(variant), width, height, e.maxDiff, e.numDiff, e.percentDiff());
    std::printf("[info]   %-9s Anzeigebild  %5dx%-5d  max diff %d   abweichend %zu (%.3f %%)\n",
                variantName(variant), width, height, d.maxDiff, d.numDiff, d.percentDiff());
}

} // namespace

int runVerify()
{
    bool ok = true;

    std::printf("CPU-Referenz (Eigenschaftstests)\n");
    ok = checkConstantImage() && ok;
    ok = checkVerticalEdge()  && ok;
    ok = checkEqualization()  && ok;

    std::printf("\nGPU gegen CPU, Stufe fuer Stufe\n");
    if (!hasCudaDevice()) {
        std::fprintf(stderr, "Keine CUDA-GPU gefunden, GPU-Tests entfallen.\n");
        return 2;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (Compute Capability %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("Toleranz: Gauss und Sobel 1 Graustufe, Histogramm und LUT exakt.\n");
    std::printf("Sobel, Histogramm und LUT bekommen das Gauss-Ergebnis der CPU als Eingabe.\n");

    // Gauß-Gewichte einmal auf die GPU laden, gilt für alle Testgrößen:
    // naiv in einen normalen Puffer, optimiert in den __constant__-Speicher.
    const auto weights = gaussWeights2D();
    DeviceBuffer<float> dWeights(weights.size());
    dWeights.upload(weights.data());
    optimized::init();

    // 640x512: Normalfall. 1001x777: kein Vielfaches der Blockgröße (Rand-Threads).
    // 7x5: kleiner als ein Block, fast nur Rand (Clamping).
    const int sizes[][2] = {{640, 512}, {1001, 777}, {7, 5}};
    for (const auto& s : sizes)
        ok = checkGaussNaive(s[0], s[1], dWeights) && ok;
    for (const auto& s : sizes)
        ok = checkGaussSeparable(s[0], s[1]) && ok;
    for (const auto& s : sizes)
        ok = checkSobel(s[0], s[1], Variant::Naive) && ok;
    for (const auto& s : sizes)
        ok = checkSobel(s[0], s[1], Variant::Optimized) && ok;
    ok = checkVerticalEdgeGpu(Variant::Naive)     && ok;
    ok = checkVerticalEdgeGpu(Variant::Optimized) && ok;
    for (const auto& s : sizes)
        ok = checkHistogram(s[0], s[1], Variant::Naive) && ok;
    for (const auto& s : sizes)
        ok = checkHistogram(s[0], s[1], Variant::Optimized) && ok;
    for (const auto& s : sizes)
        ok = checkApplyLut(s[0], s[1], Variant::Naive) && ok;
    for (const auto& s : sizes)
        ok = checkApplyLut(s[0], s[1], Variant::Optimized) && ok;

    std::printf("\n");
    infoHistogramRacy(640, 512);

    std::printf("\nEnd-to-End: GPU-Pipeline gegen CPU-Pipeline (nur Statistik, keine harte Grenze)\n");
    infoEndToEnd(640, 512, Variant::Naive);
    infoEndToEnd(640, 512, Variant::Optimized);

    std::printf("\nErgebnis: %s\n", ok ? "alle Tests bestanden" : "FEHLER gefunden");
    return ok ? 0 : 1;
}
