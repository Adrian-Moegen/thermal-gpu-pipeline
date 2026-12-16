#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "benchmark.hpp"
#include "cpu_reference.hpp"
#include "gpu_pipeline.hpp"
#include "image_compare.hpp"
#include "image_io.hpp"
#include "test_image.hpp"
#include "verify.hpp"

namespace {

void printUsage()
{
    std::printf(
        "Aufruf:\n"
        "  thermal_pipeline generate <out.pgm> [--size BxH]\n"
        "      Testbild erzeugen (Standard 640x512)\n"
        "  thermal_pipeline verify\n"
        "      CPU-Referenz und GPU-Kernel pruefen\n"
        "  thermal_pipeline run <in.pgm> [--out results/images] [--variant naive|optimized]\n"
        "      Kanten- und Anzeigebild auf CPU und GPU berechnen und als PGM schreiben\n"
        "  thermal_pipeline bench [--out results/benchmark.csv] [--runs 20] [--warmup 3]\n"
        "                         [--cpu-runs 20] [--sizes 640x512,1280x1024,1920x1080,3840x2160]\n"
        "      Laufzeiten von CPU und GPU (naiv und optimiert) messen, Ergebnis als CSV\n"
        "  thermal_pipeline profile [--size 3840x2160] [--variant naive|optimized|all]\n"
        "      GPU-Pipeline genau einmal ausfuehren (fuer Nsight Systems / Nsight Compute),\n"
        "      bei 'all' je einmal naiv und optimiert\n");
}

// "640x512" -> width = 640, height = 512
bool parseSize(const std::string& text, int& width, int& height)
{
    int w = 0, h = 0;
    char x = 0;
    if (std::sscanf(text.c_str(), "%d%c%d", &w, &x, &h) != 3 || (x != 'x' && x != 'X') ||
        w <= 0 || h <= 0)
        return false;
    width  = w;
    height = h;
    return true;
}

// "640x512,1280x1024" -> Liste von Größen
bool parseSizeList(const std::string& text, std::vector<ImageSize>& sizes)
{
    std::vector<ImageSize> result;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        ImageSize s;
        if (!parseSize(item, s.width, s.height))
            return false;
        result.push_back(s);
    }
    if (result.empty())
        return false;
    sizes = result;
    return true;
}

// Ganze Zahl >= minValue
bool parseInt(const std::string& text, int minValue, int& value)
{
    int v = 0;
    char rest = 0;
    if (std::sscanf(text.c_str(), "%d%c", &v, &rest) != 1 || v < minValue)
        return false;
    value = v;
    return true;
}

int argumentError(const char* what, const std::string& arg)
{
    std::fprintf(stderr, "Fehler: %s '%s'\n\n", what, arg.c_str());
    printUsage();
    return 1;
}

// Für run, bench und profile: ohne GPU eine klare Meldung statt eines Absturzes.
bool requireGpu()
{
    if (hasCudaDevice())
        return true;
    std::fprintf(stderr, "Fehler: keine CUDA-faehige GPU gefunden (oder kein passender Treiber).\n");
    return false;
}


// generate <out.pgm> [--size BxH]: Testbild erzeugen, schreiben und zur Kontrolle
// wieder einlesen (Round-Trip).
int cmdGenerate(int argc, char** argv)
{
    std::string path;
    int width = 640, height = 512;

    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) {
            if (!parseSize(argv[++i], width, height))
                return argumentError("ungueltige Groesse, erwartet z. B. 640x512:", argv[i]);
        } else if (path.empty() && arg.rfind("--", 0) != 0) {
            path = arg;
        } else {
            return argumentError("unbekanntes Argument", arg);
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "Fehler: Ausgabedatei fehlt\n\n");
        printUsage();
        return 1;
    }

    const Image16 original = makeTestImage(width, height);
    if (!writePGM16(path, original)) {
        std::fprintf(stderr, "Fehler: konnte %s nicht schreiben\n", path.c_str());
        return 1;
    }

    Image16 loaded;
    if (!readPGM16(path, loaded)) {
        std::fprintf(stderr, "Fehler: konnte %s nicht lesen\n", path.c_str());
        return 1;
    }

    const auto [minIt, maxIt] = std::minmax_element(loaded.data.begin(), loaded.data.end());
    const bool identical = loaded.width  == original.width &&
                           loaded.height == original.height &&
                           loaded.data   == original.data;

    std::printf("%s: %d x %d, Werte %u .. %u, Round-Trip %s\n",
                path.c_str(), loaded.width, loaded.height,
                unsigned(*minIt), unsigned(*maxIt),
                identical ? "OK" : "FEHLER");
    return identical ? 0 : 1;
}


// run <in.pgm> [--out DIR] [--variant naive|optimized]: ein Bild durch CPU- und GPU-Pipeline
// schicken und alle vier Ausgaben schreiben.
int cmdRun(int argc, char** argv)
{
    std::string inPath;
    std::string outDir = "results/images";
    Variant     variant = Variant::Naive;

    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            outDir = argv[++i];
        } else if (arg == "--variant" && i + 1 < argc) {
            if (!parseVariant(argv[++i], variant))
                return argumentError("unbekannte Variante (verfuegbar: naive, optimized)", argv[i]);
        } else if (inPath.empty() && arg.rfind("--", 0) != 0) {
            inPath = arg;
        } else {
            return argumentError("unbekanntes Argument", arg);
        }
    }
    if (inPath.empty()) {
        std::fprintf(stderr, "Fehler: Eingabedatei fehlt\n\n");
        printUsage();
        return 1;
    }
    if (!requireGpu())
        return 2;

    Image16 raw;
    if (!readPGM16(inPath, raw)) {
        std::fprintf(stderr, "Fehler: konnte %s nicht als 16-Bit-PGM lesen\n", inPath.c_str());
        return 1;
    }
    std::printf("%s: %d x %d\n", inPath.c_str(), raw.width, raw.height);

    // CPU-Pipeline
    const Image16 filtered   = cpuGauss5x5(raw);
    const Image16 edgesCpu   = cpuSobel(filtered);
    const Image8  displayCpu = cpuEqualize(filtered);

    // GPU-Pipeline
    GpuPipeline pipe(raw.width, raw.height, variant);
    Image16     edgesGpu;
    Image8      displayGpu;
    pipe.run(raw, edgesGpu, displayGpu);

    // Schreiben
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    const std::string v = variantName(variant);

    auto outPath = [&](const std::string& name) {
        std::filesystem::path p = std::filesystem::path(outDir) / name;
        return p.make_preferred().string();
    };
    const std::string edgesCpuPath   = outPath("edges_cpu.pgm");
    const std::string edgesGpuPath   = outPath("edges_gpu_" + v + ".pgm");
    const std::string displayCpuPath = outPath("display_cpu.pgm");
    const std::string displayGpuPath = outPath("display_gpu_" + v + ".pgm");

    const bool written = writePGM16(edgesCpuPath, edgesCpu) &&
                         writePGM16(edgesGpuPath, edgesGpu) &&
                         writePGM8(displayCpuPath, displayCpu) &&
                         writePGM8(displayGpuPath, displayGpu);
    if (!written) {
        std::fprintf(stderr, "Fehler: konnte die Ausgaben nicht nach %s schreiben\n", outDir.c_str());
        return 1;
    }
    std::printf("Geschrieben:\n  %s\n  %s\n  %s\n  %s\n",
                edgesCpuPath.c_str(), edgesGpuPath.c_str(), displayCpuPath.c_str(), displayGpuPath.c_str());

    // End-to-End-Statistik: nur zur Info, siehe verify.
    const CompareResult e = compareImages(edgesCpu, edgesGpu);
    const CompareResult d = compareImages(displayCpu, displayGpu);
    std::printf("GPU (%s) gegen CPU:\n", v.c_str());
    std::printf("  Kantenbild   max diff %d   abweichend %zu (%.3f %%)\n", e.maxDiff, e.numDiff, e.percentDiff());
    std::printf("  Anzeigebild  max diff %d   abweichend %zu (%.3f %%)\n", d.maxDiff, d.numDiff, d.percentDiff());
    return 0;
}


// bench [--out CSV] [--runs N] [--warmup N] [--cpu-runs N] [--sizes BxH,...]
int cmdBench(int argc, char** argv)
{
    BenchOptions opt;

    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 >= argc)
            return argumentError("unbekanntes oder unvollstaendiges Argument", arg);
        const std::string value = argv[++i];

        if (arg == "--out")
            opt.outCsv = value;
        else if (arg == "--runs") {
            if (!parseInt(value, 1, opt.runs))
                return argumentError("ungueltige Anzahl (mindestens 1):", value);
        } else if (arg == "--warmup") {
            if (!parseInt(value, 0, opt.warmup))
                return argumentError("ungueltige Anzahl (mindestens 0):", value);
        } else if (arg == "--cpu-runs") {
            if (!parseInt(value, 1, opt.cpuRuns))
                return argumentError("ungueltige Anzahl (mindestens 1):", value);
        } else if (arg == "--sizes") {
            if (!parseSizeList(value, opt.sizes))
                return argumentError("ungueltige Groessen, erwartet z. B. 640x512,1280x1024:", value);
        } else
            return argumentError("unbekanntes Argument", arg);
    }
    if (!requireGpu())
        return 2;
    return runBench(opt);
}

// profile [--size BxH] [--variant naive|optimized|all]
int cmdProfile(int argc, char** argv)
{
    int     width = 3840, height = 2160;
    Variant variant = Variant::Naive;
    bool    all     = false;   // beide Varianten nacheinander, z. B. für einen Vergleich in Nsight Compute

    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) {
            if (!parseSize(argv[++i], width, height))
                return argumentError("ungueltige Groesse, erwartet z. B. 3840x2160:", argv[i]);
        } else if (arg == "--variant" && i + 1 < argc) {
            const std::string value = argv[++i];
            if (value == "all")
                all = true;
            else if (!parseVariant(value, variant))
                return argumentError("unbekannte Variante (verfuegbar: naive, optimized, all)", value);
        } else {
            return argumentError("unbekanntes Argument", arg);
        }
    }
    if (!requireGpu())
        return 2;
    if (!all)
        return runProfile(width, height, variant);

    const int rc = runProfile(width, height, Variant::Naive);
    return rc != 0 ? rc : runProfile(width, height, Variant::Optimized);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        printUsage();
        return 1;
    }

    const std::string command = argv[1];
    if (command == "generate")
        return cmdGenerate(argc - 2, argv + 2);
    if (command == "verify")
        return runVerify();
    if (command == "run")
        return cmdRun(argc - 2, argv + 2);
    if (command == "bench")
        return cmdBench(argc - 2, argv + 2);
    if (command == "profile")
        return cmdProfile(argc - 2, argv + 2);
    if (command == "help" || command == "--help" || command == "-h") {
        printUsage();
        return 0;
    }

    std::fprintf(stderr, "Fehler: unbekannter Befehl '%s'\n\n", command.c_str());
    printUsage();
    return 1;
}
