#include "benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <optional>
#include <vector>

#include "cpu_reference.hpp"
#include "cuda_check.hpp"
#include "gpu_timer.hpp"
#include "pipeline_params.hpp"
#include "test_image.hpp"

// Hinweis: Konsolen- und Dateiausgaben sind bewusst ohne Umlaute (Windows-Konsole).

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// Stufen
// ---------------------------------------------------------------------------

enum Stage { H2D, Gauss, Sobel, Histogram, LutBuild, LutApply, D2H, Total, NumStages };

const char* const kStageNames[NumStages] = {
    "h2d", "gauss", "sobel", "histogram", "lut_build", "lut_apply", "d2h", "total",
};

// Mindestens nötige Bytes einer Stufe: Eingabe einmal lesen, Ausgabe einmal schreiben.
// Geteilt durch die Laufzeit ergibt das die effektive Bandbreite. 0 = keine sinnvolle
// Bandbreite (lut_build rechnet fast nur, total besteht aus mehreren Stufen).
double minBytes(Stage s, size_t numPixels)
{
    const double n = static_cast<double>(numPixels);
    switch (s) {
    case H2D:       return 2 * n;                      // Rohbild, 2 B pro Pixel
    case Gauss:                                        // 2 B lesen + 2 B schreiben
    case Sobel:     return 4 * n;
    case Histogram: return 2 * n + kHistBins * 4.0;    // Bild lesen + Zähler schreiben
    case LutApply:  return 3 * n + kHistBins;          // 2 B lesen + 1 B schreiben + LUT
    case D2H:       return 3 * n;                      // Kantenbild 2 B + Anzeigebild 1 B
    default:        return 0;
    }
}

// GB/s aus Bytes und Millisekunden (1 GB = 10^9 Byte, wie bei den Herstellerangaben).
double gbps(double bytes, double ms) { return bytes / (ms * 1e6); }

// ---------------------------------------------------------------------------
// Messen
// ---------------------------------------------------------------------------

struct Stats {
    double median = 0.0;
    double min    = 0.0;
    double max    = 0.0;
    int    runs   = 0;
};

// Die Messreihe kommt als Kopie und wird sortiert. Der Median ist robust gegen
// Ausreißer, etwa wenn Windows den Prozess kurz unterbricht.
Stats summarize(std::vector<double> times)
{
    Stats s;
    if (times.empty())
        return s;
    std::sort(times.begin(), times.end());
    const size_t n = times.size();
    s.runs   = static_cast<int>(n);
    s.min    = times.front();
    s.max    = times.back();
    s.median = (n % 2 == 1) ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]);
    return s;
}

// Misst fn mit std::chrono: erst warmup Läufe ohne Messung, dann runs gemessene Läufe.
template <typename Fn>
Stats measureChrono(int warmup, int runs, Fn&& fn)
{
    for (int i = 0; i < warmup; ++i)
        fn();
    std::vector<double> times;
    times.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        const auto t0 = Clock::now();
        fn();
        times.push_back(msSince(t0));
    }
    return summarize(times);
}

// Reine GPU-Stufe (Kernel oder Transfer): mit Events messen.
template <typename Fn>
Stats measureGpuEvents(GpuTimer& timer, int warmup, int runs, Fn&& fn)
{
    for (int i = 0; i < warmup; ++i)
        fn();
    CUDA_CHECK(cudaDeviceSynchronize());   // Warmup-Arbeit darf nicht in die Messung fallen
    std::vector<double> times;
    times.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        timer.start();
        fn();
        times.push_back(timer.stopMs());   // stopMs wartet, bis die GPU fertig ist
    }
    return summarize(times);
}

// GPU-Stufe, in der auch die CPU arbeitet (lut_build, total): mit std::chrono messen
// und nach jedem Lauf auf die GPU warten. Ohne das Warten würde die Messung schon
// enden, wenn die letzte Arbeit nur eingereiht, aber noch nicht erledigt ist.
template <typename Fn>
Stats measureGpuHost(int warmup, int runs, Fn&& fn)
{
    CUDA_CHECK(cudaDeviceSynchronize());
    return measureChrono(warmup, runs, [&] {
        fn();
        CUDA_CHECK(cudaDeviceSynchronize());
    });
}

// So lange laufen die Kernel vor der Messung jeder Variante, damit die GPU ihren vollen
// Takt erreicht (siehe spinUpGpu).
constexpr double kSpinUpMs = 1000.0;

// Gemessene GPU-Varianten, in dieser Reihenfolge in Tabelle und CSV.
constexpr Variant kVariants[]  = {Variant::Naive, Variant::Optimized};
constexpr int     kNumVariants = 2;

// Ergebnisse für eine Bildgröße. h2d und d2h gibt es nur auf der GPU.
// gpu[v][stage]: v ist der Index in kVariants.
struct SizeResult {
    ImageSize            size;
    double               coldMs[kNumVariants] = {};   // erster GPU-Durchlauf, ohne Warmup
    std::optional<Stats> cpu[NumStages];
    std::optional<Stats> gpu[kNumVariants][NumStages];
};

void benchCpu(const Image16& raw, int runs, SizeResult& r)
{
    const size_t n = raw.data.size();

    // Jede Stufe bekommt dieselbe Eingabe wie in der Pipeline. Die Eingaben werden
    // vorher einmal berechnet und sind nicht Teil der Messung.
    const Image16 filtered = cpuGauss5x5(raw);
    const auto    hist     = cpuHistogram(filtered);
    const auto    lut      = buildLut(hist, n);

    // Die Ergebnisse werden in diese Variablen geschrieben. Ein unbenutztes Ergebnis
    // dürfte der Compiler sonst samt Berechnung wegoptimieren.
    Image16               img16;
    Image8                img8;
    std::vector<uint32_t> histOut;
    std::vector<uint8_t>  lutOut;

    constexpr int warmup = 1;
    r.cpu[Gauss]     = measureChrono(warmup, runs, [&] { img16 = cpuGauss5x5(raw); });
    r.cpu[Sobel]     = measureChrono(warmup, runs, [&] { img16 = cpuSobel(filtered); });
    r.cpu[Histogram] = measureChrono(warmup, runs, [&] { histOut = cpuHistogram(filtered); });
    r.cpu[LutBuild]  = measureChrono(warmup, runs, [&] { lutOut = buildLut(hist, n); });
    r.cpu[LutApply]  = measureChrono(warmup, runs, [&] { img8 = cpuApplyLut(filtered, lut); });
    r.cpu[Total]     = measureChrono(warmup, runs, [&] {
        const Image16 f = cpuGauss5x5(raw);
        img16 = cpuSobel(f);
        img8  = cpuEqualize(f);   // Histogramm, LUT, Anwenden
    });
}

// Die GPU hochtakten. Während der CPU-Messung ist sie mehrere Sekunden untätig und
// wechselt in einen Stromsparzustand (RTX 2070 SUPER: P5, 765 MHz statt bis zu 2100 MHz).
// Bis der Takt wieder oben ist, vergehen einige 100 ms. Die wenigen Warmup-Läufe je Stufe
// reichen dafür nicht: Ohne diese Phase war die zuerst gemessene Variante bei identischen
// Kerneln um bis zu 20 % langsamer.
void spinUpGpu(GpuPipeline& pipe, double minMs)
{
    const auto t0 = Clock::now();
    do {
        pipe.gauss();
        pipe.sobel();
        pipe.histogram();
        pipe.applyLut();
        CUDA_CHECK(cudaDeviceSynchronize());   // sonst misst die Schleife nur das Einreihen
    } while (msSince(t0) < minMs);
}

void benchGpu(const Image16& raw, const BenchOptions& opt, int v, SizeResult& r)
{
    GpuPipeline pipe(raw.width, raw.height, kVariants[v]);   // cudaMalloc hier, nicht in der Messung
    Image16     edges;
    Image8      display;
    GpuTimer    timer;

    // Erster Durchlauf ohne Warmup ("kalt"). Er füllt außerdem alle Puffer mit gültigen
    // Daten, sodass danach jede Stufe einzeln gemessen werden kann.
    const auto t0 = Clock::now();
    pipe.run(raw, edges, display);
    r.coldMs[v] = msSince(t0);

    spinUpGpu(pipe, kSpinUpMs);

    const int w   = opt.warmup;
    const int n   = opt.runs;
    auto&     gpu = r.gpu[v];
    gpu[H2D]       = measureGpuEvents(timer, w, n, [&] { pipe.upload(raw); });
    gpu[Gauss]     = measureGpuEvents(timer, w, n, [&] { pipe.gauss(); });
    gpu[Sobel]     = measureGpuEvents(timer, w, n, [&] { pipe.sobel(); });
    gpu[Histogram] = measureGpuEvents(timer, w, n, [&] { pipe.histogram(); });   // inkl. cudaMemset
    gpu[LutBuild]  = measureGpuHost(w, n, [&] { pipe.computeLut(); });
    gpu[LutApply]  = measureGpuEvents(timer, w, n, [&] { pipe.applyLut(); });
    gpu[D2H]       = measureGpuEvents(timer, w, n, [&] { pipe.download(edges, display); });
    gpu[Total]     = measureGpuHost(w, n, [&] { pipe.run(raw, edges, display); });
}

// ---------------------------------------------------------------------------
// Ausgabe
// ---------------------------------------------------------------------------

double megapixels(const ImageSize& s) { return static_cast<double>(s.width) * s.height / 1e6; }

void printTable(const SizeResult& r)
{
    const size_t n = static_cast<size_t>(r.size.width) * r.size.height;
    std::printf("%dx%d (%.2f MP), erster GPU-Durchlauf (kalt): naiv %.2f ms, optimiert %.2f ms\n",
                r.size.width, r.size.height, megapixels(r.size), r.coldMs[0], r.coldMs[1]);
    std::printf("  %-10s %11s %11s %11s %9s %9s %10s\n",
                "Stufe", "CPU [ms]", "naiv [ms]", "opt [ms]", "CPU/opt", "naiv/opt", "opt [GB/s]");

    for (int i = 0; i < NumStages; ++i) {
        const auto& cpu   = r.cpu[i];
        const auto& naive = r.gpu[0][i];
        const auto& opt   = r.gpu[1][i];
        const double bytes = minBytes(static_cast<Stage>(i), n);

        auto ms = [](const std::optional<Stats>& s, char* buf, size_t size) {
            if (s)
                std::snprintf(buf, size, "%.4f", s->median);
        };
        auto ratio = [](const std::optional<Stats>& a, const std::optional<Stats>& b, char* buf, size_t size) {
            if (a && b)
                std::snprintf(buf, size, "%.2fx", a->median / b->median);
        };

        char cpuText[32] = "-", naiveText[32] = "-", optText[32] = "-";
        char cpuRatio[32] = "-", naiveRatio[32] = "-", gbpsText[32] = "-";
        ms(cpu, cpuText, sizeof cpuText);
        ms(naive, naiveText, sizeof naiveText);
        ms(opt, optText, sizeof optText);
        ratio(cpu, opt, cpuRatio, sizeof cpuRatio);
        ratio(naive, opt, naiveRatio, sizeof naiveRatio);   // > 1: optimiert ist schneller
        if (opt && bytes > 0)
            std::snprintf(gbpsText, sizeof gbpsText, "%.2f", gbps(bytes, opt->median));

        std::printf("  %-10s %11s %11s %11s %9s %9s %10s\n",
                    kStageNames[i], cpuText, naiveText, optText, cpuRatio, naiveRatio, gbpsText);
    }
    std::printf("\n");
}

void createParentDirectory(const std::filesystem::path& file)
{
    if (file.has_parent_path()) {
        std::error_code ec;   // Fehler hier ignorieren; das Öffnen der Datei meldet sie dann
        std::filesystem::create_directories(file.parent_path(), ec);
    }
}

bool writeCsv(const std::filesystem::path& path, const std::vector<SizeResult>& results)
{
    createParentDirectory(path);
    std::ofstream out(path);
    if (!out)
        return false;

    out << "width,height,megapixels,stage,variant,host_memory,median_ms,min_ms,max_ms,runs,gbps\n";

    auto writeRow = [&](const SizeResult& r, int stage, const char* var, const char* hostMem, const Stats& s) {
        const size_t n     = static_cast<size_t>(r.size.width) * r.size.height;
        const double bytes = minBytes(static_cast<Stage>(stage), n);
        char gbpsText[32]  = "";   // leer, wenn keine Bandbreite sinnvoll ist
        if (bytes > 0)
            std::snprintf(gbpsText, sizeof gbpsText, "%.2f", gbps(bytes, s.median));

        char line[256];
        std::snprintf(line, sizeof line, "%d,%d,%.2f,%s,%s,%s,%.4f,%.4f,%.4f,%d,%s\n",
                      r.size.width, r.size.height, megapixels(r.size), kStageNames[stage],
                      var, hostMem, s.median, s.min, s.max, s.runs, gbpsText);
        out << line;
    };

    for (const SizeResult& r : results) {
        for (int i = 0; i < NumStages; ++i) {
            if (r.cpu[i])
                writeRow(r, i, "cpu", "-", *r.cpu[i]);
            for (int v = 0; v < kNumVariants; ++v)
                if (r.gpu[v][i])
                    writeRow(r, i, variantName(kVariants[v]), "pageable", *r.gpu[v][i]);   // "pinned" folgt evtl. in Task 3
        }
    }
    return static_cast<bool>(out);
}

std::string nowText()
{
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M", &tm);
    return buf;
}

// CUDA meldet Versionen als Zahl, z. B. 13050 -> "13.5".
std::string versionText(int v)
{
    char buf[32];
    std::snprintf(buf, sizeof buf, "%d.%d", v / 1000, (v % 1000) / 10);
    return buf;
}

bool writeSystemInfo(const std::filesystem::path& path, const BenchOptions& opt)
{
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    // Speichertakt und Busbreite über cudaDeviceGetAttribute: Die entsprechenden Felder
    // in cudaDeviceProp sind seit CUDA 13 nicht mehr alle vorhanden.
    int memClockKHz = 0, busWidthBits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&busWidthBits, cudaDevAttrGlobalMemoryBusWidth, device));
    // DDR-Speicher überträgt zweimal pro Takt: 2 * Takt * Busbreite in Byte.
    const double peakGBps = 2.0 * memClockKHz * 1e3 * (busWidthBits / 8.0) / 1e9;

    int driverVersion = 0, runtimeVersion = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driverVersion));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));

#ifdef NDEBUG
    const char* buildType = "Release";
#else
    const char* buildType = "Debug";
#endif

    createParentDirectory(path);
    std::ofstream out(path);
    if (!out)
        return false;

    char line[256];
    auto put = [&](const char* key, const std::string& value) {
        std::snprintf(line, sizeof line, "%-22s %s\n", key, value.c_str());
        out << line;
    };
    char buf[128];

    put("Datum:", nowText());
    put("Build:", buildType);
    put("GPU:", prop.name);
    std::snprintf(buf, sizeof buf, "%d.%d", prop.major, prop.minor);
    put("Compute Capability:", buf);
    put("SMs:", std::to_string(prop.multiProcessorCount));
    std::snprintf(buf, sizeof buf, "%zu MB, %d Bit, %d MHz",
                  prop.totalGlobalMem / (1024 * 1024), busWidthBits, memClockKHz / 1000);
    put("Speicher:", buf);
    std::snprintf(buf, sizeof buf, "%.1f GB/s (theoretisch)", peakGBps);
    put("Speicherbandbreite:", buf);
    put("CUDA Treiber-API:", versionText(driverVersion));
    put("CUDA Laufzeit:", versionText(runtimeVersion));
    std::snprintf(buf, sizeof buf, "GPU %.0f ms hochtakten, dann %d Warmup + %d Laeufe, "
                  "CPU 1 Warmup + %d Laeufe (je Stufe)",
                  kSpinUpMs, opt.warmup, opt.runs, opt.cpuRuns);
    put("Messung:", buf);
    put("Hostspeicher:", "pageable");
    return static_cast<bool>(out);
}

} // namespace

int runBench(const BenchOptions& opt)
{
#ifndef NDEBUG
    std::printf("WARNUNG: Debug-Build. Die Messwerte sind nicht aussagekraeftig,\n"
                "         fuer echte Messungen den Release-Build nehmen.\n\n");
#endif

    // Den CUDA-Kontext vorab anlegen. Das dauert einige 100 ms und würde sonst in der
    // ersten Messung landen. cudaFree(0) gibt nichts frei, erzwingt aber die Initialisierung.
    const auto t0 = Clock::now();
    CUDA_CHECK(cudaFree(0));
    const double contextMs = msSince(t0);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s, CUDA-Kontext angelegt in %.1f ms\n", prop.name, contextMs);
    std::printf("GPU: %d Warmup + %d Laeufe je Stufe, CPU: 1 Warmup + %d Laeufe je Stufe\n\n",
                opt.warmup, opt.runs, opt.cpuRuns);

    std::vector<SizeResult> results;
    for (const ImageSize& s : opt.sizes) {
        std::printf("Messe %dx%d ...\n", s.width, s.height);
        std::fflush(stdout);   // sofort anzeigen; die CPU-Messung bei 4K dauert einige Sekunden

        SizeResult r;
        r.size = s;
        const Image16 raw = makeTestImage(s.width, s.height);
        benchCpu(raw, opt.cpuRuns, r);
        for (int v = 0; v < kNumVariants; ++v)
            benchGpu(raw, opt, v, r);
        printTable(r);
        results.push_back(r);
    }

    const std::filesystem::path csvPath = opt.outCsv;
    const std::filesystem::path sysPath = csvPath.parent_path() / "system.txt";
    if (!writeCsv(csvPath, results)) {
        std::fprintf(stderr, "Fehler: konnte %s nicht schreiben\n", csvPath.string().c_str());
        return 1;
    }
    if (!writeSystemInfo(sysPath, opt)) {
        std::fprintf(stderr, "Fehler: konnte %s nicht schreiben\n", sysPath.string().c_str());
        return 1;
    }
    std::printf("Geschrieben: %s\n", std::filesystem::absolute(csvPath).string().c_str());
    std::printf("             %s\n", std::filesystem::absolute(sysPath).string().c_str());
    return 0;
}

int runProfile(int width, int height, Variant variant)
{
    const Image16 raw = makeTestImage(width, height);

    GpuPipeline pipe(width, height, variant);
    Image16     edges;
    Image8      display;
    pipe.run(raw, edges, display);   // genau einmal: jeder Kernel erscheint einmal im Bericht

    std::printf("profile: Pipeline einmal ausgefuehrt (%dx%d, Variante %s)\n",
                width, height, variantName(variant));
    return 0;
}
