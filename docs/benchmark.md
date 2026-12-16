# Benchmark und Profiling

Messergebnisse der Pipeline auf CPU, GPU naiv und GPU optimiert, die eingesetzten Optimierungen, die Messmethode und die Auswertung mit Nsight. Zurück zum [README](../README.md). Wie du die Messungen selbst ausführst, steht in der [Anleitung](anleitung.md).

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

## Ergebnisse: CPU, GPU naiv und GPU optimiert

Gemessen mit `thermal_pipeline bench` im Release-Build. Rohdaten: [results/benchmark.csv](../results/benchmark.csv), Systemdaten: [results/system.txt](../results/system.txt).

**Ganze Pipeline** (Stufe `total`, vom Hochladen des Rohbilds bis zum Herunterladen beider Ausgaben):

| Bildgröße | CPU [ms] | GPU naiv [ms] | GPU optimiert [ms] | CPU ÷ GPU optimiert | Anteil der Transfers (optimiert) |
|---|---:|---:|---:|---:|---:|
| 640×512 | 12,14 | 0,47 | 0,49 | 25× | 76 % |
| 1280×1024 | 51,77 | 1,44 | 1,83 | 28× | 75 % |
| 1920×1080 | 82,18 | 2,64 | 2,47 | 33× | 74 % |
| 3840×2160 | 353,34 | 11,66 | 11,94 | 30× | 92 % |

**Nur die Kernel** (`gauss` + `sobel` + `histogram` + `lut_apply`, ohne Transfers und `lut_build`):

| Bildgröße | GPU naiv [ms] | GPU optimiert [ms] | naiv ÷ optimiert |
|---|---:|---:|---:|
| 640×512 | 0,142 | 0,125 | 1,13× |
| 1280×1024 | 0,276 | 0,202 | 1,37× |
| 1920×1080 | 0,429 | 0,265 | 1,62× |
| 3840×2160 | 1,554 | 0,786 | 1,98× |

**Einzelne Stufen bei 3840×2160:**

| Stufe | CPU [ms] | GPU naiv [ms] | GPU optimiert [ms] | CPU ÷ optimiert | naiv ÷ optimiert | optimiert effektiv [GB/s] |
|---|---:|---:|---:|---:|---:|---:|
| `h2d` (Rohbild hochladen) | – | 3,96 | 4,63 | – | gleicher Code | 3,6 |
| `gauss` | 224,09 | 0,593 | 0,352 | 636× | 1,68× | 94,2 |
| `sobel` | 89,18 | 0,186 | 0,260 | 343× | 0,72× | 127,7 |
| `histogram` | 17,88 | 0,648 | 0,098 | 182× | 6,59× | 168,8 |
| `lut_build` (CDF und LUT) | 0,014 | 0,069 | 0,059 | 0,2× | gleicher Code | – |
| `lut_apply` | 19,40 | 0,127 | 0,076 | 256× | 1,67× | 328,4 |
| `d2h` (beide Ausgaben herunterladen) | – | 6,08 | 6,37 | – | gleicher Code | 3,9 |
| `total` | 353,34 | 11,66 | 11,94 | 30× | 0,98× | – |

Was die Zahlen zeigen:

- **Die optimierten Kernel sind bei 4K zusammen doppelt so schnell** (1,55 → 0,79 ms). Am meisten bringt das Histogramm (6,6×): Jeder Block zählt zuerst in sein eigenes Histogramm im Shared Memory. Die Threads stehen also nicht mehr bei den `atomicAdd` auf dieselben Bins im Global Memory Schlange. Gauß und LUT werden etwa 1,7-mal schneller.
- **Der Sobel mit Shared-Memory-Kachel ist bei allen Bildgrößen langsamer als der naive** (0,72× bei 4K). Laden der Kachel, `__syncthreads()` und die Indexrechnung kosten mehr, als die Kachel spart. Nsight Compute zeigt den Grund: Schon der naive Kernel bekommt die Nachbarpixel zu 71 % aus dem L1-Cache, und beide Kernel lesen das Bild nur einmal aus dem DRAM. Die Kachel spart also keinen DRAM-Verkehr, kostet aber zusätzliche Befehle und Wartezeit an `__syncthreads()` (siehe [Profiling](#profiling)).
- **Je kleiner das Bild, desto weniger bringt die Optimierung** (Kernel 1,13× bei 640×512, 1,98× bei 4K). Bei kleinen Bildern fallen feste Kosten stärker ins Gewicht: Der separierbare Gauß startet zwei Kernel statt einem, und jeder Block von Histogramm und LUT muss zuerst seinen Shared Memory vorbereiten (4096 Bins auf 0 setzen bzw. die LUT laden).
- **Die Transfers bestimmen die Laufzeit, deshalb ändert sich `total` kaum.** Bei 4K brauchen Hoch- und Herunterladen 10,0 der 11,7 ms (naiv). Die 0,77 ms, die die optimierten Kernel sparen, sind nur etwa 7 % davon.
- **Im `total` ist optimiert in diesem Lauf bei drei von vier Größen sogar langsamer. Das ist Messrauschen, kein Effekt der Kernel.** `h2d`, `d2h` und `lut_build` sind in beiden Varianten derselbe Code, unterscheiden sich aber um bis zu 0,7 ms (`h2d` bei 4K: 3,96 gegen 4,63 ms). Die Einzelläufe von `total` streuen bei 4K von 10,1 bis 14,2 ms (naiv) bzw. von 9,7 bis 14,8 ms (optimiert), also viel stärker, als die Kernel sparen. Grund ist der pageable Hostspeicher: Die CPU kopiert die Daten stückweise durch einen Puffer des Treibers, und das hängt von CPU-Takt und Hintergrundlast ab. Für den Vergleich der Varianten zählen deshalb die Kernelzeiten. Sie werden mit CUDA-Events gemessen und sind stabil. Pinned Memory würde die Transfers beschleunigen und das Rauschen verringern.
- **Die optimierten Kernel nutzen die Speicherbandbreite deutlich besser.** Die RTX 2070 SUPER schafft theoretisch 448 GB/s. Die LUT erreicht effektiv 328 GB/s (naiv 196 GB/s), das Histogramm 169 GB/s (naiv 26 GB/s). Der naive Gauß kommt nur auf 56 GB/s. Laut Nsight Compute bremst ihn nicht das DRAM, sondern die Zahl der Ladebefehle (siehe [Profiling](#profiling)). Beim separierbaren Gauß sind die angezeigten 94 GB/s zu niedrig: Die Rechnung geht von 4 B pro Pixel aus (Eingabe lesen, Ausgabe schreiben). Tatsächlich schreibt und liest er zusätzlich den float-Zwischenpuffer, zusammen 12 B pro Pixel, das entspricht etwa 280 GB/s. Nsight Compute misst 278 GB/s.
- **`lut_build` lohnt sich nicht auf der GPU.** Die Rechnung selbst ist winzig, aber die beiden kleinen Transfers kosten je eine feste Startzeit. Die Stufe läuft trotzdem in der GPU-Pipeline, weil das Histogramm schon auf der GPU liegt.

## Optimierungsmethoden

Die optimierten Kernel stehen in [src/kernels_optimized.cu](../src/kernels_optimized.cu), die naiven in [src/kernels_naive.cu](../src/kernels_naive.cu).

| Stufe | Techniken in der optimierten Version | naiv ÷ optimiert (3840×2160) |
|---|---|---:|
| Gauß 5×5 | **Separierbarer Filter:** zwei Durchläufe (1×5 waagerecht, dann 5×1 senkrecht) statt 5×5, also 10 statt 25 Lesezugriffe und Multiplikationen pro Pixel. Das Zwischenergebnis liegt in einem float-Puffer.<br>**`__constant__`-Speicher** für die 5 Gewichte (naiv: 25 Gewichte im Global Memory).<br>**`#pragma unroll`** für die Schleife.<br>Kein Shared Memory. | 1,68× |
| Sobel | **Shared-Memory-Kachel** 18×18 (16×16-Block plus 1 Pixel Rand, der „Halo“). Alle Threads laden gemeinsam, danach `__syncthreads()`. | 0,72× (langsamer) |
| Histogramm | **Privatisierung:** Jeder Block zählt in ein eigenes Histogramm im Shared Memory. Am Ende werden nur die nicht-leeren Bins per `atomicAdd` ins globale Histogramm addiert.<br>**Grid-Stride-Loop:** Ein Thread bearbeitet mehrere Pixel.<br>**Gridgröße über die Occupancy-API** (`cudaOccupancyMaxActiveBlocksPerMultiprocessor` × Anzahl SMs): nur so viele Blöcke, wie gleichzeitig auf die GPU passen. Dadurch muss weniger zusammengeführt werden. | 6,59× |
| LUT anwenden | **LUT im Shared Memory,** wortweise geladen (1024 × 4 Byte statt 4096 × 1 Byte).<br>**Vektorisierte Zugriffe:** `ushort4` lesen und `uchar4` schreiben, also 4 Pixel pro Speicherzugriff, plus eigene Behandlung für den Rest bei `n % 4`.<br>**Grid-Stride-Loop** und **Occupancy-API** wie beim Histogramm. | 1,67× |

Faktor über 1: Die optimierte Version ist schneller. Die Werte stammen aus [results/benchmark.csv](../results/benchmark.csv), wie die Tabellen oben. Die LUT selbst (`lut_build`) wird in beiden Varianten gleich auf der CPU berechnet.

## Messmethode

- **Release-Build.** Im Debug-Build gibt `bench` eine Warnung aus.
- **Vorbereitung:** `cudaFree(0)` legt den CUDA-Kontext vor der ersten Messung an (hier etwa 100 bis 200 ms). Alle GPU-Puffer werden einmal angelegt, `cudaMalloc` taucht in keiner Messung auf.
- **Varianten:** Je Bildgröße werden erst die CPU, dann GPU naiv und GPU optimiert mit demselben Testbild gemessen, jede GPU-Variante mit eigener `GpuPipeline`. In der CSV unterscheidet die Spalte `variant` sie (`cpu`, `naive`, `optimized`).
- **Hochtakten:** Vor jeder GPU-Variante laufen die Kernel 1 s lang ohne Messung. Während der CPU-Messung ist die GPU mehrere Sekunden untätig und wechselt in einen Stromsparzustand (P5, 765 MHz statt bis zu 2100 MHz). Ohne diese Phase war die zuerst gemessene Variante bei identischen Kerneln bis zu 20 % langsamer.
- **Warmup und Median:** Je Stufe 3 Warmup-Läufe auf der GPU (1 auf der CPU), danach 20 gemessene Läufe. In der CSV stehen Median, Minimum und Maximum.
- **GPU:** Kernel und Transfers werden mit CUDA-Events gemessen. `lut_build` und `total` werden mit `std::chrono` gemessen, weil dort auch die CPU arbeitet; nach jedem Lauf wird auf die GPU gewartet.
- **CPU:** `std::chrono::steady_clock`.
- **Transfers getrennt:** `h2d` und `d2h` sind eigene Stufen. Der Hostspeicher ist normaler (pageable) Speicher; Pinned Memory folgt eventuell später.
- **Effektive Bandbreite** (`gbps`): die mindestens nötigen Bytes (Eingabe einmal lesen, Ausgabe einmal schreiben) geteilt durch den Median. Beim Gauß sind das 2 B + 2 B pro Pixel.

Hinweise zur Einordnung:

- **Die CPU-Referenz läuft auf einem Kern und ohne SIMD.** Sie ist auf Lesbarkeit geschrieben, nicht auf Geschwindigkeit. Die Faktoren sind also eine obere Schranke für den Vorsprung der GPU gegenüber gut optimiertem CPU-Code.
- **Windows (WDDM):** Der Treiber sammelt Kernel-Starts und schickt sie gebündelt ab, deshalb schwanken einzelne Zeiten. Der Median fängt das ab. Bei 640×512 liegen die Kernelzeiten bei einigen 10 µs und damit nahe an der Startlatenz eines Kernels.
- **Energiesparplan:** Diese Messung lief mit dem Plan „Ausbalanciert“. Turbo und Energiesparplan beeinflussen vor allem die CPU-Zeiten.

## Profiling

Die Befehle für Nsight Systems und Nsight Compute stehen in der Anleitung unter [Profiling mit Nsight](anleitung.md#profiling-mit-nsight).

**Nsight Systems** (Zeitachse eines einzelnen Durchlaufs bei 3840×2160, `thermal_pipeline profile --variant naive` bzw. `--variant optimized`):

| Vorgang | naiv | optimiert |
|---|---|---|
| Memcpy HtoD: Rohbild (16,6 MB) | 3,36 ms | 2,74 ms |
| Gauß | `gaussNaiveKernel` 0,70 ms | `gaussRowKernel` 0,20 ms + `gaussColKernel` 0,20 ms |
| Sobel | `sobelNaiveKernel` 0,22 ms | `sobelTiledKernel` 0,29 ms |
| Histogramm | `histogramGlobalAtomicKernel` 0,75 ms | `histogramSharedKernel` 0,09 ms |
| LUT anwenden | `lutNaiveKernel` 0,14 ms | `lutSharedKernel` 0,06 ms |
| **Kernel zusammen** | **1,81 ms** | **0,85 ms** |
| Memcpy DtoH: Kantenbild (16,6 MB) | 3,38 ms | 3,32 ms |
| Memcpy DtoH: Anzeigebild (8,3 MB) | 1,64 ms | 1,53 ms |
| Anteil der Transfers an der GPU-Zeit | 82,3 % | 89,9 % |

Naiv:

![Nsight Systems, Zeitachse der naiven Variante bei 3840×2160: grüner Upload links, vier kurze Kernel in der Mitte, zwei rote Downloads rechts](../results/nsys/timeline_naive.png)

Optimiert:

![Nsight Systems, Zeitachse der optimierten Variante bei 3840×2160: grüner Upload links, fünf kurze Kernel in der Mitte, zwei rote Downloads rechts](../results/nsys/timeline_optimized.png)

Die Balken der Transfers sind deutlich länger als die der Kernel. Bei der naiven Variante entfallen von der Zeit, in der die GPU arbeitet, 82,3 % auf Transfers und nur 17,7 % auf Kernel (Prozentwerte links in der Zeitachse). Die optimierten Kernel brauchen zusammen weniger als die Hälfte (1,81 → 0,85 ms), dadurch steigt der Anteil der Transfers auf 89,9 %. Die Zeitachse zeigt dasselbe wie der Benchmark: Das Histogramm gewinnt am meisten (0,75 → 0,09 ms), der Sobel mit Kachel ist langsamer als der naive (0,22 → 0,29 ms). Die Zeiten stammen aus einem einzigen Durchlauf ohne Warmup und weichen deshalb etwas von den Medianen des Benchmarks ab. Hoch- und Herunterladen sind in beiden Varianten derselbe Code, die Unterschiede dort sind Messrauschen (siehe [Ergebnisse](#ergebnisse-cpu-gpu-naiv-und-gpu-optimiert)).

Im Bild fallen außerdem Lücken auf, in denen die GPU nichts tut:

- **1,6 ms (naiv) bzw. 1,1 ms (optimiert) vor dem ersten Kernel:** CUDA lädt den GPU-Code erst beim ersten Kernel-Start (Lazy Loading).
- **8,4 ms bzw. 8,1 ms vor dem Download:** Beim ersten Aufruf legt `GpuPipeline::download` die beiden Ausgabebilder im Hauptspeicher an (`resize`, zusammen 25 MB). In dieser Zeit macht die CPU keinen CUDA-Aufruf.
- **0,39 ms vor `lutSharedKernel` (nur optimiert):** Laut der Zeile *CUDA API* ruft die CPU den Kernel-Start direkt nach dem Hochladen der LUT auf, die GPU beginnt aber erst 0,35 ms nach diesem Aufruf. Vermutlich schickt der Windows-Treiber den Start verzögert ab (siehe WDDM unter [Messmethode](#messmethode)). Im naiven Lauf beginnt `lutNaiveKernel` noch während des Aufrufs.

Die ersten beiden Lücken gibt es nur beim ersten Durchlauf. Im Benchmark fallen sie durch den Warmup weg.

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

![Nsight Compute, GPU Speed Of Light Throughput des naiven Gauß: Compute (SM) und Memory je 62 %](../results/ncu/gauss_naive_sol.png)

*Memory Workload Analysis:* der Weg der Daten vom Kernel über L1 und L2 bis zum DRAM (*Device Memory*).

![Nsight Compute, Memory Workload Analysis des naiven Gauß: 12,96 Mio. globale Ladeanfragen, L1-Trefferrate 92 %, 60 MB vom L2 in den L1, 17,65 MB aus dem DRAM gelesen](../results/ncu/gauss_naive_memory.png)

*PM Sampling:* der Verlauf über die 0,63 ms des Kernels.

![Nsight Compute, PM Sampling des naiven Gauß: aktive Warps und SM-Auslastung über die ganze Laufzeit konstant hoch, DRAM-Durchsatz durchgehend niedrig](../results/ncu/gauss_naive_pm_sampling.png)

Der naive Gauß ist nicht durch die DRAM-Bandbreite begrenzt. Das Speicherdiagramm zeigt den Weg der Daten. Der Kernel stellt 12,96 Mio. Ladeanfragen an den L1-Cache, also 50 pro Warp, und die Trefferrate liegt bei 92 %. Vom L2 kommen noch 60 MB, aus dem DRAM nur 17,7 MB, kaum mehr als das Bild selbst. Das PM Sampling zeigt: Das bleibt über die ganze Laufzeit so, der DRAM-Durchsatz steigt nie deutlich an. Was bremst, ist die Zahl der Ladebefehle: 50 pro Pixel, davon 25 für Gewichte, die für alle Threads gleich sind. Die Warteschlange für Speicherbefehle ist ständig voll (*LG Throttle*). Beide Balken im Speed-Of-Light-Diagramm kommen von der Load/Store-Einheit, die Rechenwerke sind nur zu 23 % ausgelastet. Genau hier setzt die optimierte Version an: Gewichte in `__constant__` und ein separierbarer Filter mit 10 statt 25 Pixelzugriffen (siehe [Optimierungsmethoden](#optimierungsmethoden)).

**Nsight Compute, naiv und optimiert** (alle 9 Kernel bei 3840×2160 in einem Bericht, `thermal_pipeline profile --variant all`, `--set full`):

| Stufe | naiv [µs] | optimiert [µs] | naiv ÷ optimiert | DRAM naiv [GB/s] | DRAM optimiert [GB/s] |
|---|---:|---:|---:|---:|---:|
| Gauß | 634 | 360 (2 × 180) | 1,76× | 54 | 278 |
| Sobel | 188 | 263 | 0,71× | 176 | 128 |
| Histogramm | 680 | 84 | 8,1× | 28 | 213 |
| LUT anwenden | 117 | 62 | 1,88× | 212 | 389 |
| **zusammen** | **1619** | **769** | **2,1×** | | |

DRAM: aus dem DRAM gelesene und geschriebene Bytes geteilt durch die Dauer. Die RTX 2070 SUPER schafft theoretisch 448 GB/s. Die Faktoren passen zum Benchmark (Gauß 1,68×, Sobel 0,72×, Histogramm 6,6×, LUT 1,67×).

Die Seite *Summary* in Nsight Compute zeigt alle 9 Kernel auf einen Blick. Die Spalten *Estimated Speedup* und *Runtime Improvement* sind Schätzungen von Nsight, was seine Optimierungshinweise bringen könnten, keine Messwerte.

![Nsight Compute, Summary aller 9 Kernel: Dauer, Compute- und Memory-Throughput, Register pro Thread, Grid- und Blockgröße](../results/ncu/summary_all.png)

Für die Diagramme war jeweils der naive Kernel als *Baseline* gesetzt und der optimierte ausgewählt. In den Balkendiagrammen ist **blau der optimierte und grün der naive Kernel**. Im Speicherdiagramm stehen die Werte des optimierten Kernels, in Klammern die Änderung gegenüber dem naiven, bezogen auf den alten Wert (keine Prozentpunkte).

*Gauß* (`gaussRowKernel` gegen `gaussNaiveKernel`, GPU Speed Of Light Throughput):

![Nsight Compute, Speed Of Light von gaussRowKernel (blau) gegen gaussNaiveKernel (grün): Compute 39 % statt 62 %, Memory 65 % statt 62 %](../results/ncu/gauss_row_sol.png)

Der separierbare Gauß führt 31,9 statt 52,1 Mio. Befehle aus (Zeile 17,6 und Spalte 14,3 Mio.) und stellt 2,6 statt 13 Mio. globale Ladeanfragen. Die Warteschlange für Speicherbefehle läuft nicht mehr voll: *LG Throttle* sinkt von 16,6 auf 0,4 Takte pro Befehl. Jetzt bremst das DRAM. Compute fällt auf 39 %, Memory steigt auf 65 %, beide Kernel bewegen je 278 GB/s. Der Grund ist der float-Zwischenpuffer: `gaussRowKernel` liest 17 MB und schreibt 33 MB, `gaussColKernel` liest die 33 MB wieder und schreibt 16 MB. Das sind zusammen 100 MB, der naive Kernel kommt mit 34 MB aus. Möglich wäre als nächster Schritt, beide Durchläufe in einem Kernel mit Shared Memory zu rechnen, damit der Zwischenpuffer nicht durch das DRAM muss.

*Sobel* (`sobelTiledKernel` gegen `sobelNaiveKernel`, Memory Workload Analysis und Warp State Statistics):

![Nsight Compute, Memory Workload Analysis von sobelTiledKernel mit sobelNaiveKernel als Baseline: 356 400 globale Ladeanfragen (−82,81 %), dafür 2,07 Mio. Anfragen an den Shared Memory, L1-Trefferrate 12,5 %, 17,2 MB aus dem DRAM gelesen (+0,63 %)](../results/ncu/sobel_tiled_memory.png)

![Nsight Compute, Warp State Statistics von sobelTiledKernel (blau) gegen sobelNaiveKernel (grün): neu Stall Barrier mit 3,9 Takten pro Befehl, Stall MIO Throttle höher, Stall Long Scoreboard niedriger](../results/ncu/sobel_tiled_warp_state.png)

Damit ist geklärt, warum die Kachel nichts bringt. Schon der naive Sobel holt die Nachbarpixel zu 71 % aus dem L1-Cache, und beide Kernel lesen das Bild nur etwa einmal aus dem DRAM (17,1 bzw. 17,2 MB). Die Kachel spart also keinen DRAM-Verkehr. Sie ändert nur, woher die Nachbarpixel kommen: Pro Warp gibt es weiterhin 8 Ladeanfragen für die 8 Nachbarn, jetzt an den Shared Memory statt an den L1 (2,07 Mio.). Die L1-Trefferrate fällt auf 12,5 %, weil über den L1 nur noch die Kachel geladen wird und dabei fast jedes Pixel nur einmal. Dazu kommen Kosten, die der naive Kernel nicht hat:

- **33 % mehr Befehle** (27,2 statt 20,5 Mio.) für das Laden der Kachel mit Rand und die Indexrechnung.
- **Stall Barrier:** Im Schnitt 3,9 Takte pro Befehl warten die Warps an `__syncthreads()`, bis alle Threads des Blocks ihren Teil der Kachel geladen haben.
- **Stall MIO Throttle** steigt von 0,16 auf 1,28 Takte: Die Warteschlange für Shared-Memory-Befehle ist öfter voll.

Das Warten auf den globalen Speicher (*Stall Long Scoreboard*) sinkt nur von 9,2 auf 7,4 Takte, *Stall LG Throttle* von 1,2 auf 0 (im unteren, nicht abgebildeten Teil des Diagramms). Unterm Strich ist der Kernel 40 % langsamer (188 → 263 µs).

*Histogramm* (`histogramSharedKernel` gegen `histogramGlobalAtomicKernel`, GPU Speed Of Light Throughput):

![Nsight Compute, Speed Of Light von histogramSharedKernel (blau) gegen histogramGlobalAtomicKernel (grün): Compute 22 % statt 3 %, Memory 51 % statt 16 %](../results/ncu/histogram_shared_sol.png)

Die Balken zeigen nicht die Dauer, sondern welchen Anteil ihrer Höchstleistung die GPU während des Kernels erreicht. Ein längerer Balken heißt: Die Hardware ist besser ausgelastet. Beide Kernel lesen dasselbe Bild (rund 17 MB aus dem DRAM). Der naive schafft dabei nur 28 GB/s und braucht 680 µs, der optimierte 213 GB/s und ist nach 84 µs fertig.

Beim naiven Kernel warten die Warps fast die ganze Zeit. Ein Warp führt im Schnitt nur alle 324 Takte einen Befehl aus (der naive Sobel alle 17), die Scheduler geben nur in 2 % der Takte einen Befehl aus. Grund sind die 259 200 `atomicAdd`-Anfragen an das globale Histogramm, eine pro Warp mit je 32 Additionen. Benachbarte Pixel haben oft ähnliche Werte und treffen dasselbe Bin, und Additionen auf dieselbe Adresse muss der L2-Cache nacheinander ausführen. Die Warps warten auf Daten aus dem Speicher (*Stall Long Scoreboard*, 142 Takte pro Befehl), auf Platz in der Warteschlange für Speicherbefehle (*Stall LG Throttle*, 46) und am Ende darauf, dass ihre Additionen abgearbeitet sind (*Stall Drain*, 88). Der optimierte Kernel zählt im Shared Memory und schickt nur noch 8 987 Anfragen an das globale Histogramm.

*LUT anwenden:* `lutSharedKernel` erreicht 389 von theoretisch 448 GB/s. Viel schneller geht dieser Kernel nicht mehr, er ist durch die Speicherbandbreite begrenzt.

Nsight Compute fixiert den Takt und leert vor der Messung die Caches. Die Dauer ist deshalb nicht direkt mit dem Benchmark vergleichbar.
