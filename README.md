# thermal-gpu-pipeline

CUDA-Pipeline zur Verarbeitung von 16-Bit-Wärmebildern auf der GPU, gemessen gegen eine CPU-Referenz und später nach HIP (AMD) portiert.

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

## aktueller Stand

CPU vs. GPU naiven Kernel + Benchmark

## nächster Schritt

Optimieren und Pofilen
Portierung nach HIP Learning?/Dokumentation?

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
| Gauß 5×5 | ✔ | ✔ | noh offen |
| Sobel | ✔ | ✔ | noch offen |
| Histogramm | ✔ | ✔ (globales `atomicAdd`) | noch offen |
| LUT anwenden | ✔ | ✔ | noch offen |

## AI Assitent

Claude Opus 5.5

files generiert:

- pipeline_params.hpp
- image_io.cpp
- image_io.hpp
- gpu_timer.hpp
- cpu_reference.hpp
- cpu_reference.cpp
- image_compare.hpp
- verify.cpp
- verify.hpp
- benchmark.cpp
- benchmark.hpp
- CMakePresets.json
- CMakeLists.txt
- .gitignore
- .vscode(settings.json,tasks.json)
- README.md

### Ergebnisbilder

Das synthetische Testbild (640×512) und die beiden Ausgaben der GPU-Pipeline. Die Ausgaben der CPU sind Pixel für Pixel identisch.

| Eingabe (16 Bit) | Kantenbild (16 Bit) | Anzeigebild (8 Bit) |
|---|---|---|
| ![Eingabe](results/images/input.png) | ![Kantenbild](results/images/edges_gpu_naive.png) | ![Anzeigebild](results/images/display_gpu_naive.png) |

- **Eingabe:** kühler Hintergrund mit Verlauf, drei warme Objekte, Sensorrauschen.
- **Kantenbild:** nur die Umrisse der Objekte. Das Rauschen hat der Gauß-Filter vorher weitgehend geglättet.
- **Anzeigebild:** Der Hintergrund nutzt jetzt den ganzen Bereich von Schwarz bis Weiß, im Eingabebild lag er im dunklen Drittel. Der Histogrammausgleich gibt den häufigsten Werten den meisten Kontrastumfang, und das ist hier der Hintergrund.

Zum Ansehen wurden die PGM-Dateien mit `scripts/pgm_to_png.py` in PNG umgewandelt (Minimum schwarz, Maximum weiß).

## Ergebnisse: CPU gegen GPU naiv

Gemessen mit `thermal_pipeline bench` im Release-Build. Rohdaten: [results/benchmark.csv](results/benchmark.csv), Systemdaten: [results/system.txt](results/system.txt).

**Ganze Pipeline** (Stufe `total`, vom Hochladen des Rohbilds bis zum Herunterladen beider Ausgaben):

| Bildgröße | CPU [ms] | GPU naiv [ms] | Faktor | Anteil der Transfers an der GPU-Zeit |
|---|---:|---:|---:|---:|
| 640×512 | 11,83 | 0,50 | 24× | 63 % |
| 1280×1024 | 50,52 | 1,55 | 33× | 69 % |
| 1920×1080 | 84,22 | 3,21 | 26× | 82 % |
| 3840×2160 | 345,89 | 13,39 | 26× | 69 % |

**Einzelne Stufen bei 3840×2160:**

| Stufe | CPU [ms] | GPU naiv [ms] | Faktor | GPU effektiv [GB/s] |
|---|---:|---:|---:|---:|
| `h2d` (Rohbild hochladen) | – | 3,49 | – | 4,8 |
| `gauss` | 225,83 | 0,99 | 229× | 33,7 |
| `sobel` | 88,00 | 0,29 | 305× | 115,0 |
| `histogram` | 18,30 | 1,15 | 16× | 14,4 |
| `lut_build` (CDF und LUT) | 0,018 | 0,046 | 0,4× | – |
| `lut_apply` | 17,00 | 0,18 | 97× | 141,3 |
| `d2h` (beide Ausgaben herunterladen) | – | 5,79 | – | 4,3 |
| `total` | 345,89 | 13,39 | 26× | – |

Was die Zahlen zeigen:

- **Die Transfers bestimmen die Laufzeit.** Bei 4K brauchen Hoch- und Herunterladen zusammen 9,3 der 13,4 ms, alle Kernel zusammen nur etwa 2,6 ms. Deshalb ist der Gauß-Kernel allein 229-mal schneller als die CPU, die ganze Pipeline aber nur 26-mal.
- **Kein Kernel nutzt die Speicherbandbreite aus.** Die RTX 2070 SUPER schafft theoretisch 448 GB/s. Der Gauß erreicht effektiv 34 GB/s. Laut Nsight Compute bremst ihn nicht das DRAM, sondern die Zahl der Ladebefehle (siehe [Profiling](#profiling)). Das Histogramm ist mit 14 GB/s der langsamste Kernel im Verhältnis zur Datenmenge: Viele Threads zählen gleichzeitig in dieselben Bins, und die `atomicAdd` auf dieselbe Adresse kommen nacheinander dran. Genau hier setzt Task 3 an.
- **`lut_build` lohnt sich nicht auf der GPU.** Die Rechnung selbst ist winzig, aber die beiden kleinen Transfers kosten je eine feste Startzeit. Die Stufe läuft trotzdem in der GPU-Pipeline, weil das Histogramm schon auf der GPU liegt.

### Messmethode

- **Release-Build.** Im Debug-Build gibt `bench` eine Warnung aus.
- **Vorbereitung:** `cudaFree(0)` legt den CUDA-Kontext vor der ersten Messung an (hier etwa 130 ms). Alle GPU-Puffer werden einmal angelegt, `cudaMalloc` taucht in keiner Messung auf.
- **Warmup und Median:** Je Stufe 3 Warmup-Läufe auf der GPU (1 auf der CPU), danach 20 gemessene Läufe. In der CSV stehen Median, Minimum und Maximum.
- **GPU:** Kernel und Transfers werden mit CUDA-Events gemessen. `lut_build` und `total` werden mit `std::chrono` gemessen, weil dort auch die CPU arbeitet; nach jedem Lauf wird auf die GPU gewartet.
- **CPU:** `std::chrono::steady_clock`.
- **Transfers getrennt:** `h2d` und `d2h` sind eigene Stufen. Der Hostspeicher ist normaler (pageable) Speicher; Pinned Memory folgt eventuell später.
- **Effektive Bandbreite** (`gbps`): die mindestens nötigen Bytes (Eingabe einmal lesen, Ausgabe einmal schreiben) geteilt durch den Median. Beim Gauß sind das 2 B + 2 B pro Pixel.

Hinweise zur Einordnung:

- **Die CPU-Referenz läuft auf einem Kern und ohne SIMD.** Sie ist auf Lesbarkeit geschrieben, nicht auf Geschwindigkeit. Die Faktoren sind also eine obere Schranke für den Vorsprung der GPU gegenüber gut optimiertem CPU-Code.
- **Windows (WDDM):** Der Treiber sammelt Kernel-Starts und schickt sie gebündelt ab, deshalb schwanken einzelne Zeiten. Der Median fängt das ab. Bei 640×512 liegen die Kernelzeiten bei einigen 10 µs und damit nahe an der Startlatenz eines Kernels.
- **Energiesparplan:** Diese Messung lief mit dem Plan „Ausbalanciert“. Turbo und Energiesparplan beeinflussen vor allem die CPU-Zeiten.

### Profiling

**Nsight Systems** (Zeitachse eines einzelnen Durchlaufs bei 3840×2160, `thermal_pipeline profile`):

| Vorgang | Dauer |
|---|---:|
| Memcpy HtoD: Rohbild (16,6 MB) | 3,36 ms |
| `gaussNaiveKernel` | 0,70 ms |
| `sobelNaiveKernel` | 0,22 ms |
| `histogramGlobalAtomicKernel` | 0,75 ms |
| `lutNaiveKernel` | 0,14 ms |
| Memcpy DtoH: Kantenbild (16,6 MB) | 3,38 ms |
| Memcpy DtoH: Anzeigebild (8,3 MB) | 1,64 ms |

![Nsight Systems, Zeitachse eines Durchlaufs bei 3840×2160: grüner Upload links, vier kurze Kernel in der Mitte, zwei rote Downloads rechts](results/nsys/timeline_naive.png)

Die Balken der Transfers sind deutlich länger als die der Kernel. Von der Zeit, in der die GPU arbeitet, entfallen 82,3 % auf Transfers und nur 17,7 % auf Kernel (Prozentwerte links in der Zeitachse). Im Bild fallen außerdem zwei Lücken auf, in denen die GPU nichts tut:

- **1,6 ms vor dem ersten Kernel:** CUDA lädt den GPU-Code erst beim ersten Kernel-Start (Lazy Loading).
- **8,4 ms vor dem Download:** Beim ersten Aufruf legt `GpuPipeline::download` die beiden Ausgabebilder im Hauptspeicher an (`resize`, zusammen 25 MB). In dieser Zeit macht die CPU keinen CUDA-Aufruf.

Beide Lücken gibt es nur beim ersten Durchlauf. Im Benchmark fallen sie durch den Warmup weg.

**Nsight Compute** (`gaussNaiveKernel` bei 3840×2160, `--set full`):

| Kennzahl | Wert |
|---|---:|
| Dauer (SM-Takt 1,76 GHz, Caches vorher geleert) | 0,63 ms |
| Speed Of Light: Memory / Compute | 62 % / 62 % |
| L1/TEX-Durchsatz | 97,6 % |
| DRAM-Durchsatz | 12 % (54 GB/s) |
| aus dem DRAM gelesen / geschrieben (Bildgröße 16,6 MB) | 17,7 MB / 16,5 MB |
| L1-Trefferrate | 92 % |
| Ladebefehle pro Thread | 50 (25 Pixel, 25 Gewichte) |
| häufigster Grund für Wartezeit | *LG Throttle*, 70 % |
| Auslastung der FMA-Pipeline | 23 % |
| Occupancy theoretisch / erreicht (60 Register pro Thread) | 100 % / 89 % |

*GPU Speed Of Light Throughput:* Compute und Memory liegen beide bei 62 %.

![Nsight Compute, GPU Speed Of Light Throughput des naiven Gauß: Compute (SM) und Memory je 62 %](results/ncu/gauss_naive_sol.png)

*Memory Workload Analysis:* der Weg der Daten vom Kernel über L1 und L2 bis zum DRAM (*Device Memory*).

![Nsight Compute, Memory Workload Analysis des naiven Gauß: 12,96 Mio. globale Ladeanfragen, L1-Trefferrate 92 %, 60 MB vom L2 in den L1, 17,65 MB aus dem DRAM gelesen](results/ncu/gauss_naive_memory.png)

*PM Sampling:* der Verlauf über die 0,63 ms des Kernels.

![Nsight Compute, PM Sampling des naiven Gauß: aktive Warps und SM-Auslastung über die ganze Laufzeit konstant hoch, DRAM-Durchsatz durchgehend niedrig](results/ncu/gauss_naive_pm_sampling.png)

Der naive Gauß ist nicht durch die DRAM-Bandbreite begrenzt. Das Speicherdiagramm zeigt den Weg der Daten. Der Kernel stellt 12,96 Mio. Ladeanfragen an den L1-Cache, also 50 pro Warp, und die Trefferrate liegt bei 92 %. Vom L2 kommen noch 60 MB, aus dem DRAM nur 17,7 MB, kaum mehr als das Bild selbst. Das PM Sampling zeigt: Das bleibt über die ganze Laufzeit so, der DRAM-Durchsatz steigt nie deutlich an. Was bremst, ist die Zahl der Ladebefehle: 50 pro Pixel, davon 25 für Gewichte, die für alle Threads gleich sind. Die Warteschlange für Speicherbefehle ist ständig voll (*LG Throttle*). Beide Balken im Speed-Of-Light-Diagramm kommen von der Load/Store-Einheit, die Rechenwerke sind nur zu 23 % ausgelastet. Später in zukünftiger Version: Gewichte in `__constant__` und ein separierbarer Filter mit 10 statt 25 Pixelzugriffen.

Nsight Compute fixiert den Takt und leert vor der Messung die Caches. Die Dauer ist deshalb nicht direkt mit dem Benchmark vergleichbar.

## Testsystem

Alle Messwerte in diesem Projekt stammen von diesem Rechner:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER (Turing, Compute Capability 7.5, 40 SMs, 8 GB, 448 GB/s) |
| Treiber | 621.40 |
| CUDA | 13.5 (nvcc V13.5.37) |
| CPU | AMD Ryzen 5 2600 (6 Kerne) |
| Betriebssystem | Windows 11 Pro |
| Host-Compiler | MSVC (Visual Studio 2022 Build Tools) |
| Profiler | Nsight Systems 2026.5.2, Nsight Compute 2026.4.0 |

## Voraussetzungen

| | Windows | Linux |
|---|---|---|
| CUDA Toolkit | ✔ | ✔ |
| CMake | ≥ 3.24 | ≥ 3.24 |
| Host-Compiler | Visual Studio 2022 mit Workload „Desktopentwicklung mit C++“ | GCC (von deiner CUDA-Version unterstützt) |
| Build-Tool | MSBuild (kommt mit Visual Studio) | `ninja` (z. B. `sudo apt install ninja-build`) |
| Python (für die Skripte) | Anaconda (numpy, Pillow) | Python 3 mit numpy und Pillow |

Außerdem brauchst du eine NVIDIA-GPU mit passendem Treiber.

## Bauen

Die Presets in `CMakePresets.json` legen Generator und Plattform fest. Unter jedem Betriebssystem wird nur das passende Preset angezeigt.

**Windows**
```
cmake --preset windows
cmake --build --preset windows-debug
```

**Linux**
```
cmake --preset linux
cmake --build --preset linux-debug
```

Für einen optimierten Build nimmst du `windows-release` bzw. `linux-release`. Messungen sind nur im Release-Build aussagekräftig.

### Visual-Studio-Instanz (Windows)

Das Preset `windows` legt die Visual-Studio-Installation über `CMAKE_GENERATOR_INSTANCE` fest (derzeit die *Build Tools 2022*). Grund: Ist zusätzlich Visual Studio 2026 installiert, wählt CMake sonst dessen MSBuild, und das bricht beim CUDA-Compilertest mit `PathTooLongException` ab (Fehlermeldung: *„CUDA_ARCHITECTURES is set to "native", but no NVIDIA GPU was detected"*). Auf einem anderen Rechner passt du den Pfad in `CMakePresets.json` an, z. B. `C:/Program Files/Microsoft Visual Studio/2022/Community`. Danach in VS Code **CMake: Delete Cache and Reconfigure** ausführen.

### GPU-Architektur

Standardmäßig wird für die GPU im eigenen Rechner kompiliert (`CMAKE_CUDA_ARCHITECTURES=native`). Für eine andere oder fehlende GPU (z. B. auf einem CI-Server) gibst du die Architektur explizit an:
```
cmake --preset linux -DCMAKE_CUDA_ARCHITECTURES=86
```

## Ausführen

Die Beispiele nutzen unter Windows den Release-Build und werden im Hauptordner des Repos gestartet; die Ausgabepfade (`results/...`) sind relativ dazu. Für den Debug-Build ersetzt du `Release` durch `Debug`, unter Linux `\` durch `/`.

### hello

Der erste Kernel, eine Vektoraddition:
```
build\Release\hello.exe
```
Erwartete Ausgabe:
```
3907 blocks x 256 threads = 1000192 threads for n = 1000000, errors: 0
```

### thermal_pipeline

```
thermal_pipeline generate <out.pgm> [--size BxH]
thermal_pipeline verify
thermal_pipeline run <in.pgm> [--out results/images] [--variant naive]
thermal_pipeline bench [--out results/benchmark.csv] [--runs 20] [--warmup 3]
                       [--cpu-runs 20] [--sizes 640x512,1280x1024,1920x1080,3840x2160]
thermal_pipeline profile [--size 3840x2160] [--variant naive]
```

Ohne Befehl zeigt das Programm diese Hilfe an. Ohne CUDA-GPU enden `verify`, `run`, `bench` und `profile` mit einer Meldung und Exit-Code 2.

**`generate`** erzeugt ein synthetisches Wärmebild: einen Verlauf als kühle Umgebung, drei warme Kreise mit harten Kanten und normalverteiltes Rauschen. Es schreibt das Bild als 16-Bit-PGM und liest es zur Kontrolle wieder ein:
```
build\Release\thermal_pipeline.exe generate data\test_thermal.pgm
```
Erwartete Ausgabe:
```
data\test_thermal.pgm: 640 x 512, Werte 13501 .. 58156, Round-Trip OK
```

**`verify`** prüft zuerst die CPU-Referenz mit Eingaben, deren richtiges Ergebnis man kennt (Eigenschaftstests). Danach vergleicht es jede GPU-Stufe einzeln Pixel für Pixel mit der CPU:
```
build\Release\thermal_pipeline.exe verify
```
Erwartete Ausgabe (die Zahlen beim Histogramm ohne Atomics ändern sich bei jedem Lauf):
```
CPU-Referenz (Eigenschaftstests)
[verify] konstantes Bild: Gauss = Bild, Sobel = 0, 1 Bin, LUT = 0         OK
[verify] senkrechte Kante: Sobel nur an der Kante, Wert 20000             OK
[verify] Histogrammausgleich: Summe = N, LUT monoton, 0 .. 255            OK

GPU gegen CPU, Stufe fuer Stufe
GPU: NVIDIA GeForce RTX 2070 SUPER (Compute Capability 7.5)
Toleranz: Gauss und Sobel 1 Graustufe, Histogramm und LUT exakt.
Sobel, Histogramm und LUT bekommen das Gauss-Ergebnis der CPU als Eingabe.
[verify] Gauss naiv          640x512    max diff 0   abweichend 0        OK
[verify] Gauss naiv         1001x777    max diff 0   abweichend 0        OK
[verify] Gauss naiv            7x5      max diff 0   abweichend 0        OK
[verify] Sobel naiv          640x512    max diff 0   abweichend 0        OK
[verify] Sobel naiv         1001x777    max diff 0   abweichend 0        OK
[verify] Sobel naiv            7x5      max diff 0   abweichend 0        OK
[verify] senkrechte Kante (GPU): Sobel nur an der Kante, Wert 20000       OK
[verify] Histogramm atomic   640x512    max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] Histogramm atomic  1001x777    max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] Histogramm atomic     7x5      max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] LUT naiv            640x512    max diff 0   abweichend 0        OK
[verify] LUT naiv           1001x777    max diff 0   abweichend 0        OK
[verify] LUT naiv              7x5      max diff 0   abweichend 0        OK

Histogramm ohne Atomics, 640x512 (absichtlich falsch, nur zur Info)
[info]   Lauf 1: Summe    9420 statt 327680 (97.1 % verloren), 1586 von 2063 belegten Bins falsch
[info]   Lauf 2: Summe    9655 statt 327680 (97.1 % verloren), 1579 von 2063 belegten Bins falsch

End-to-End: GPU-Pipeline gegen CPU-Pipeline (nur Statistik, keine harte Grenze)
[info]   Kantenbild     640x512    max diff 0   abweichend 0 (0.000 %)
[info]   Anzeigebild    640x512    max diff 0   abweichend 0 (0.000 %)

Ergebnis: alle Tests bestanden
```

Die Testgrößen sind bewusst gewählt:
- 640×512 ist der Normalfall.
- 1001×777 ist kein Vielfaches der Blockgröße 16 und prüft die überzähligen Threads am Rand.
- 7×5 ist kleiner als ein Block und prüft das Clamping.

Zu den Toleranzen:
- **Gauß und Sobel: 1 Graustufe** für Rundungsunterschiede. Die GPU rechnet `a * b + c` als FMA (fused multiply-add) und rundet dabei einmal statt zweimal. Beim Gauß ist die Abweichung trotzdem exakt 0: Mit den Binomialgewichten (Vielfache von 1/256) ist jedes Zwischenergebnis exakt als `float` darstellbar. Beim Sobel ist sie in den Testbildern ebenfalls 0.
- **Histogramm und LUT: exakt.** Zählen und Nachschlagen in einer Tabelle runden nicht.
- **Histogramm ohne Atomics:** ein absichtlich falscher Kernel als Lehrstück. Gleichzeitige Zugriffe auf denselben Bin gehen verloren. Die Meldung zeigt das, lässt `verify` aber nicht scheitern.
- **End-to-End:** nur eine Statistik. Eine Abweichung von 1 im Gauß könnte einen Pixel in den Nachbar-Bin schieben und seinen Anzeigewert um mehrere Stufen ändern. Die harten Prüfungen sind die Tests der einzelnen Stufen.

Exit-Code: 0, wenn alles stimmt; 1, wenn ein Test fehlschlägt; 2 ohne CUDA-GPU.

**`run`** schickt ein Bild durch die CPU- und die GPU-Pipeline und schreibt vier Dateien:
```
build\Release\thermal_pipeline.exe run data\test_thermal.pgm
```
Erwartete Ausgabe:
```
data\test_thermal.pgm: 640 x 512
Geschrieben:
  results\images\edges_cpu.pgm
  results\images\edges_gpu_naive.pgm
  results\images\display_cpu.pgm
  results\images\display_gpu_naive.pgm
GPU (naive) gegen CPU:
  Kantenbild   max diff 0   abweichend 0 (0.000 %)
  Anzeigebild  max diff 0   abweichend 0 (0.000 %)
```
Zum Ansehen wandelst du die Bilder mit `scripts/pgm_to_png.py` in PNG um (siehe [Python-Skripte](#python-skripte)).

**`bench`** misst CPU und GPU Stufe für Stufe und schreibt `results/benchmark.csv` und `results/system.txt`. Die volle Messung dauert etwa 25 Sekunden. Ein Schnelltest:
```
build\Release\thermal_pipeline.exe bench --sizes 640x512 --runs 3 --cpu-runs 3
```
Während der Messung zeigt die Konsole je Bildgröße eine Tabelle:
```
640x512 (0.33 MP), erster GPU-Durchlauf (kalt): 1.92 ms
  Stufe         CPU [ms]  GPU naiv [ms]   CPU/GPU  GPU [GB/s]
  h2d                  -         0.0976         -        6.72
  gauss           8.0732         0.0384    210.4x       34.16
  ...
```
Die CSV hat eine Zeile pro Messung (Long-Format):
```
width,height,megapixels,stage,variant,host_memory,median_ms,min_ms,max_ms,runs,gbps
640,512,0.33,gauss,cpu,-,8.0732,8.0267,8.6500,20,0.16
640,512,0.33,gauss,naive,pageable,0.0384,0.0369,0.0468,20,34.16
```

**`profile`** führt die GPU-Pipeline genau einmal aus, ohne Warmup und ohne Wiederholungen. So bleiben die Berichte von Nsight klein, und jeder Kernel kommt genau einmal vor:
```
build\Release\thermal_pipeline.exe profile --variant naive
```

### Profiling mit Nsight

`nsys` und `ncu` liegen nach der Installation meist nicht im PATH. Dann nimmst du den vollen Pfad, z. B. `"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe"` bzw. `"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\ncu.bat"`.

Zeitachse mit Nsight Systems:
```
nsys profile --trace=cuda --output results/nsys/pipeline_naive build\Release\thermal_pipeline.exe profile --variant naive
```

Bericht für den naiven Gauß mit Nsight Compute:
```
ncu --set full -k regex:gaussNaive -c 1 -o results/ncu/gauss_naive build\Release\thermal_pipeline.exe profile --variant naive
```

Nsight Compute 2026 speichert den Bericht komprimiert als `results/ncu/gauss_naive.ncu-repz`. Du öffnest ihn in der Oberfläche von Nsight Compute (*File → Open*) oder siehst ihn im Terminal an:
```
ncu --import results/ncu/gauss_naive.ncu-repz --page details
```

Meldet `ncu` den Fehler `ERR_NVGPUCTRPERM`, fehlt der Zugriff auf die Leistungszähler der GPU: NVIDIA-Systemsteuerung → *Desktop* → **Entwicklereinstellungen aktivieren**, dann links *Entwickler* → **GPU-Leistungsindikatoren verwalten** → „Allen Benutzern Zugriff auf die GPU-Leistungsindikatoren erlauben“ → *Übernehmen*. Alternativ das Terminal als Administrator starten.

Die Berichte (`*.nsys-rep`, `*.ncu-rep`, `*.ncu-repz`) sind groß und stehen in `.gitignore`. Ins Repo kommen nur die Screenshots.

## Tests

`verify` ist als CTest eingetragen:
- **VS Code:** links in der Seitenleiste **Testing** (Reagenzglas-Symbol) öffnen und den Test `verify` starten. Alternativ `Strg+Shift+P` → **CMake: Run Tests**.
- **Kommandozeile:** `ctest --preset windows-debug` (bzw. `windows-release`, `linux-debug`, `linux-release`).

## Python-Skripte

Die Skripte brauchen numpy und Pillow, beides ist in Anaconda enthalten. Unter Windows startest du sie aus dem **Anaconda Prompt** heraus. Alternativ rufst du Python mit vollem Pfad auf, z. B. `%USERPROFILE%\anaconda3\python.exe`.

| Skript | Aufgabe |
|---|---|
| `scripts/png_to_pgm.py eingabe.png ausgabe.pgm` | Wandelt ein beliebiges Bild (PNG, TIFF, …) in ein 16-Bit-PGM um. 16-Bit-Graustufen werden unverändert übernommen. 8-Bit-Werte werden mit 257 multipliziert, damit 255 zu 65535 wird. Farbbilder werden vorher in Graustufen umgewandelt. |
| `scripts/pgm_to_png.py eingabe.pgm ausgabe.png [--no-stretch]` | Wandelt ein PGM (8 oder 16 Bit) in ein 8-Bit-PNG zum Ansehen um. Standardmäßig wird der kleinste Wert schwarz und der größte weiß. |

Beispiel für die Ausgaben von `run`:
```
python scripts\pgm_to_png.py results\images\edges_gpu_naive.pgm results\images\edges_gpu_naive.png
python scripts\pgm_to_png.py results\images\display_gpu_naive.pgm results\images\display_gpu_naive.png
```

## VS Code

Mit der Extension **CMake Tools** werden die Presets automatisch erkannt. Wähle beim ersten Öffnen ein Configure- und ein Build-Preset aus. Danach baut `Strg+Shift+B` das Projekt.

Nach Änderungen an `CMakeLists.txt` oder `CMakePresets.json`: `Strg+Shift+P` → **CMake: Configure**.

`thermal_pipeline` braucht einen Befehl als Argument. Am einfachsten startest du es im Terminal von VS Code (`Strg+ö`) mit den Befehlen aus dem Abschnitt [Ausführen](#ausführen).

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
│  ├─ device_buffer.hpp    GPU-Speicher, der sich selbst freigibt
│  ├─ cuda_check.hpp       Makro CUDA_CHECK für die Fehlerprüfung
│  ├─ image_io.hpp/.cpp    PGM lesen und schreiben (16 und 8 Bit)
│  ├─ image_compare.hpp    Bilder pixelweise vergleichen
│  ├─ test_image.hpp/.cpp  synthetisches Wärmebild
│  └─ hello.cu             Hello-Kernel (Vektoraddition)
├─ scripts/                png_to_pgm.py, pgm_to_png.py
├─ data/                   kleine Testbilder
├─ results/                benchmark.csv, system.txt, Ergebnisbilder, Nsight-Screenshots
└─ README.md            
```
