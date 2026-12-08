#pragma once
#include <string>
#include <vector>

#include "gpu_pipeline.hpp"

struct ImageSize {
    int width  = 0;
    int height = 0;
};

// Optionen für "bench". Die Standardwerte entsprechen dem Umsetzungsplan.
struct BenchOptions {
    std::string outCsv  = "results/benchmark.csv";   // system.txt landet im selben Ordner
    int runs    = 20;   // gemessene GPU-Läufe je Stufe
    int warmup  = 3;    // GPU-Warmup-Läufe je Stufe (nicht gemessen)
    int cpuRuns = 20;   // gemessene CPU-Läufe je Stufe (vorher 1 Warmup-Lauf)
    std::vector<ImageSize> sizes = {{640, 512}, {1280, 1024}, {1920, 1080}, {3840, 2160}};
};

// Befehl "bench": misst CPU-Referenz und GPU-Pipeline Stufe für Stufe und schreibt
// die Ergebnisse als CSV (Long-Format, eine Zeile pro Messung) und system.txt.
// Rückgabe: Exit-Code.
int runBench(const BenchOptions& opt);

// Befehl "profile": führt die GPU-Pipeline genau einmal aus, ohne Warmup und ohne
// Wiederholungen. Gedacht für Nsight Systems und Nsight Compute.
// Rückgabe: Exit-Code.
int runProfile(int width, int height, Variant variant);
