## Projektziel & Lernziel

CUDA-Pipeline zur Verarbeitung von 16-Bit-Wärmebildern auf der GPU, gemessen gegen eine CPU-Referenz und später nach HIP (AMD) portiert. Als Lernziel gilt erlernen der CUDA-Pipeline, Portierung mit hipfy, Benchmark mit Nsight Systems und Nsight Compute und ein besseres Verständnis zur gpu Programmierung im Allgemeinen.

## thermal-gpu-pipeline

```text
Aus einem 16-Bit-Rohbild entstehen Kantenbild und Anzeigebild
Jede Stufe gibt es als CPU-Referenz, naive und optimierte CUDA-Version

+--------------------+    +--------------------+    +--------------------+    +====================+
|   16-Bit-Rohbild   |--->|  Gauß-Filter 5x5   |--->|       Sobel        |--->|     Kantenbild     |
| PGM, z. B. 640x512 |    |     entrauscht     |    |  Gradientenbetrag  |    |     Ausgabe 1      |
+--------------------+    +----------+---------+    +--------------------+    +====================+
                                     |
                                     v
                          +--------------------+    +--------------------+    +====================+
                          |     Histogramm     |--->|    CDF und LUT     |--->| 8-Bit-Anzeigebild  |
                          | 4096 Bins, Atomics |    | 16->8 Bit abbilden |    |  Ausgabe 2 (AGC)   |
                          +--------------------+    +--------------------+    +====================+
```

Weitere Dokumente: (vorübergehende Dokumentation)
- [Benchmark und Profiling](docs/benchmark.md): Testsystem, Messergebnisse, Optimierungsmethoden, Messmethode, Nsight Systems und Nsight Compute
- [Anleitung](docs/anleitung.md): Voraussetzungen, Bauen, alle Befehle mit erwarteten Ausgaben, Tests, Python-Skripte, VS Code

## aktueller Stand

CPU vs. GPU naive Kernel vs. GPU optimierte Kernel + Benchmark + Auswertung/Benchmark mit Nsight Systems und Nsight Compute

## nächster Schritt

- weitere Optimierungsschritte? (optinal)
- Portierung nach HIP
- anpassungen an der Dokumentation des Projektes
- Learnings? (optional)

## Pipeline

Aus einem 16-Bit-Rohbild entstehen zwei Ausgaben. Beide gehen vom gefilterten Bild aus:

```
16-Bit-Rohbild --> Gauß 5x5 --+--> Sobel ---------------------------> Kantenbild (16 Bit)
                              |
                              +--> Histogramm --> CDF und LUT -----> Anzeigebild (8 Bit)
```

| Stufe | Umsetzung |
|---|---|
| Gauß 5×5 | entrauscht das Bild. Binomialgewichte 1-4-6-4-1 / 16 als Näherung eines Gauß-Filters mit σ ≈ 1. Ränder per Clamp-to-Edge: Koordinaten außerhalb des Bildes werden auf den nächsten Randpixel gesetzt. |
| Sobel | Gradientenbetrag √(gx² + gy²) / 8. Das Teilen durch 8 hält den Wert ohne Abschneiden in 16 Bit. |
| Histogrammausgleich | 4096 Bins (Pixelwert um 4 Bit nach rechts geschoben). Aus der kumulierten Verteilung (CDF) entsteht eine Tabelle (LUT), die 16-Bit-Werte auf 8 Bit abbildet. Das ist eine einfache Form der automatischen Kontrastregelung (AGC) von Wärmebildkameras. Die CDF hat nur 4096 Werte und wird auch in der GPU-Pipeline auf der CPU berechnet. |

Alle Parameter stehen zentral in [src/pipeline_params.hpp](src/pipeline_params.hpp), damit CPU und GPU garantiert mit denselben Werten rechnen.

| Stufe | CPU-Referenz | GPU naiv | GPU optimiert |
|---|---|---|---|
| Gauß 5×5 | ✔ | ✔ | ✔ (separierbar, Gewichte in `__constant__`) |
| Sobel | ✔ | ✔ | ✔ (Shared-Memory-Kachel, aber langsamer als naiv) |
| Histogramm | ✔ | ✔ (globales `atomicAdd`) | ✔ (privatisiert im Shared Memory) |
| LUT anwenden | ✔ | ✔ | ✔ (LUT im Shared Memory, Vektorzugriffe) |

## Ergebnisbilder

Das synthetische Testbild (640×512) und die beiden Ausgaben der GPU-Pipeline. Die Ausgaben der CPU und der optimierten GPU-Version sind Pixel für Pixel identisch.

| Eingabe (16 Bit) | Kantenbild (16 Bit) | Anzeigebild (8 Bit) |
|---|---|---|
| ![Eingabe](results/images/input.png) | ![Kantenbild](results/images/edges_gpu_naive.png) | ![Anzeigebild](results/images/display_gpu_naive.png) |

- **Eingabe:** kühler Hintergrund mit Verlauf, drei warme Objekte, Sensorrauschen.
- **Kantenbild:** nur die Umrisse der Objekte. Das Rauschen hat der Gauß-Filter vorher weitgehend geglättet.
- **Anzeigebild:** Der Hintergrund nutzt jetzt den ganzen Bereich von Schwarz bis Weiß, im Eingabebild lag er im dunklen Drittel. Der Histogrammausgleich gibt den häufigsten Werten den meisten Kontrastumfang, und das ist hier der Hintergrund.

Zum Ansehen wurden die PGM-Dateien mit `scripts/pgm_to_png.py` in PNG umgewandelt (Minimum schwarz, Maximum weiß).

## Ergebnisse in Kürze

Gemessen auf einer RTX 2070 SUPER bei 3840×2160:

- **Die GPU-Pipeline ist etwa 30-mal schneller als die CPU-Referenz** (353 ms gegen knapp 12 ms).
- **Die optimierten Kernel sind zusammen etwa doppelt so schnell wie die naiven** (1,55 → 0,79 ms). Am meisten bringt das privatisierte Histogramm (6,6×). Der Sobel mit Shared-Memory-Kachel ist dagegen langsamer als der naive.
- **Die ganze Pipeline wird dadurch kaum schneller**, weil 86 bis 92 % der GPU-Zeit auf die Transfers zwischen Hauptspeicher und GPU entfallen.

Alle Tabellen, die Erklärungen dazu und die Auswertung mit Nsight stehen in [Benchmark und Profiling](docs/benchmark.md).

## Schnellstart

Unter Windows, im Hauptordner des Repos:
```
cmake --preset windows
cmake --build --preset windows-release
build\Release\thermal_pipeline.exe verify
build\Release\thermal_pipeline.exe run data\test_thermal.pgm --variant optimized
```

Voraussetzungen, Linux, alle Befehle und VS Code: [Anleitung](docs/anleitung.md).

## Projektstruktur

```
thermal-gpu-pipeline/
├─ CMakeLists.txt
├─ CMakePresets.json
├─ src/
│  ├─ main.cpp             Kommandozeile (generate, verify, run, bench, profile)
│  ├─ verify.hpp/.cpp      Korrektheitstests
│  ├─ benchmark.hpp/.cpp   Befehle bench und profile
│  ├─ gpu_pipeline.hpp/.cpp  GPU-Pipeline: Puffer und Ablauf der Stufen
│  ├─ gpu_timer.hpp        Zeitmessung mit CUDA-Events
│  ├─ pipeline_params.hpp  gemeinsame Parameter für CPU und GPU
│  ├─ cpu_reference.hpp/.cpp  Gauß, Sobel, Histogrammausgleich auf der CPU
│  ├─ kernels.hpp          Host-Funktionen, die die GPU-Kernel starten
│  ├─ kernels_naive.cu     erste GPU-Versionen (ein Thread pro Pixel)
│  ├─ kernels_optimized.cu optimierte GPU-Versionen (siehe docs/benchmark.md)
│  ├─ device_buffer.hpp    GPU-Speicher, der sich selbst freigibt
│  ├─ cuda_check.hpp       Makro CUDA_CHECK für die Fehlerprüfung
│  ├─ image_io.hpp/.cpp    PGM lesen und schreiben (16 und 8 Bit)
│  ├─ image_compare.hpp    Bilder pixelweise vergleichen
│  ├─ test_image.hpp/.cpp  synthetisches Wärmebild
│  └─ hello.cu             Hello-Kernel (Vektoraddition)
├─ docs/
│  ├─ benchmark.md         Messergebnisse, Optimierungen, Messmethode, Profiling
│  └─ anleitung.md         Voraussetzungen, Bauen, Ausführen, Tests
├─ scripts/                png_to_pgm.py, pgm_to_png.py
├─ data/                   kleine Testbilder
├─ results/                benchmark.csv, system.txt, Ergebnisbilder, Nsight-Screenshots
└─ README.md
```

## AI-Assistent

Claude Opus 5.5

Für die Recherche und Erstellung des Codes wurde AI mitverwendet. AI-generiert sind die Bildgenerierung, CPU-Referenz, Benchmark und Docs.
