# Anleitung: Bauen und Ausführen

Voraussetzungen, Bauen, alle Befehle mit ihren erwarteten Ausgaben, Tests, Python-Skripte und VS Code. Zurück zum [README](../README.md). Die Messergebnisse stehen in [Benchmark und Profiling](benchmark.md).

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
thermal_pipeline run <in.pgm> [--out results/images] [--variant naive|optimized]
thermal_pipeline bench [--out results/benchmark.csv] [--runs 20] [--warmup 3]
                       [--cpu-runs 20] [--sizes 640x512,1280x1024,1920x1080,3840x2160]
thermal_pipeline profile [--size 3840x2160] [--variant naive|optimized|all]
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
[verify] Gauss separierbar   640x512    max diff 0   abweichend 0        OK
[verify] Gauss separierbar  1001x777    max diff 0   abweichend 0        OK
[verify] Gauss separierbar     7x5      max diff 0   abweichend 0        OK
[verify] Sobel naiv          640x512    max diff 0   abweichend 0        OK
[verify] Sobel naiv         1001x777    max diff 0   abweichend 0        OK
[verify] Sobel naiv            7x5      max diff 0   abweichend 0        OK
[verify] Sobel Kachel        640x512    max diff 0   abweichend 0        OK
[verify] Sobel Kachel       1001x777    max diff 0   abweichend 0        OK
[verify] Sobel Kachel          7x5      max diff 0   abweichend 0        OK
[verify] senkrechte Kante (GPU, naiv): Sobel nur an der Kante, 20000      OK
[verify] senkrechte Kante (GPU, Kachel): Sobel nur an der Kante, 20000    OK
[verify] Histogramm atomic   640x512    max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] Histogramm atomic  1001x777    max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] Histogramm atomic     7x5      max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] Histogramm privat   640x512    max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] Histogramm privat  1001x777    max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] Histogramm privat     7x5      max diff 0   abweichend 0 Bins, Summe = N  OK
[verify] LUT naiv            640x512    max diff 0   abweichend 0        OK
[verify] LUT naiv           1001x777    max diff 0   abweichend 0        OK
[verify] LUT naiv              7x5      max diff 0   abweichend 0        OK
[verify] LUT shared          640x512    max diff 0   abweichend 0        OK
[verify] LUT shared         1001x777    max diff 0   abweichend 0        OK
[verify] LUT shared            7x5      max diff 0   abweichend 0        OK

Histogramm ohne Atomics, 640x512 (absichtlich falsch, nur zur Info)
[info]   Lauf 1: Summe    9583 statt 327680 (97.1 % verloren), 1570 von 2063 belegten Bins falsch
[info]   Lauf 2: Summe    9454 statt 327680 (97.1 % verloren), 1591 von 2063 belegten Bins falsch

End-to-End: GPU-Pipeline gegen CPU-Pipeline (nur Statistik, keine harte Grenze)
[info]   naive     Kantenbild     640x512    max diff 0   abweichend 0 (0.000 %)
[info]   naive     Anzeigebild    640x512    max diff 0   abweichend 0 (0.000 %)
[info]   optimized Kantenbild     640x512    max diff 0   abweichend 0 (0.000 %)
[info]   optimized Anzeigebild    640x512    max diff 0   abweichend 0 (0.000 %)

Ergebnis: alle Tests bestanden
```

Die Testgrößen sind bewusst gewählt:
- 640×512 ist der Normalfall.
- 1001×777 ist kein Vielfaches der Blockgröße 16 und prüft die überzähligen Threads am Rand.
- 7×5 ist kleiner als ein Block und prüft das Clamping.
- 1001×777 (777.777 Pixel) und 7×5 (35 Pixel) sind außerdem keine Vielfachen von 4. Sie prüfen, ob die vektorisierte LUT (4 Pixel pro Zugriff) den Rest richtig behandelt.
- Die senkrechte Kante im Bild 48×40 liegt genau auf einer Blockgrenze (x = 16). Bei der Sobel-Kachel kommt der Nachbarpixel dort aus dem geladenen Rand.

Zu den Toleranzen:
- **Gauß und Sobel: 1 Graustufe** für Rundungsunterschiede. Die GPU rechnet `a * b + c` als FMA (fused multiply-add) und rundet dabei einmal statt zweimal. Beim Gauß ist die Abweichung trotzdem exakt 0: Mit den Binomialgewichten (Vielfache von 1/256) ist jedes Zwischenergebnis exakt als `float` darstellbar. Das gilt auch für den separierbaren Gauß, obwohl er in einer anderen Reihenfolge summiert. Beim Sobel ist sie in den Testbildern ebenfalls 0.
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
Mit `--variant optimized` rechnet die GPU mit den optimierten Kerneln. Die Dateien heißen dann `edges_gpu_optimized.pgm` und `display_gpu_optimized.pgm`.

Zum Ansehen wandelst du die Bilder mit `scripts/pgm_to_png.py` in PNG um (siehe [Python-Skripte](#python-skripte)).

**`bench`** misst CPU, GPU naiv und GPU optimiert Stufe für Stufe und schreibt `results/benchmark.csv` und `results/system.txt`. Die volle Messung dauert etwa 35 Sekunden. Ein Schnelltest:
```
build\Release\thermal_pipeline.exe bench --sizes 640x512 --runs 3 --cpu-runs 3
```
Während der Messung zeigt die Konsole je Bildgröße eine Tabelle:
```
640x512 (0.33 MP), erster GPU-Durchlauf (kalt): naiv 1.94 ms, optimiert 1.79 ms
  Stufe         CPU [ms]   naiv [ms]    opt [ms]   CPU/opt  naiv/opt opt [GB/s]
  h2d                  -      0.1002      0.1016         -     0.99x       6.45
  gauss           8.2607      0.0339      0.0245   337.22x     1.38x      53.51
  ...
```
`CPU/opt` und `naiv/opt` sind Faktoren. Werte über 1 bedeuten, dass die optimierte GPU-Version schneller ist. `opt [GB/s]` ist die effektive Bandbreite der optimierten Version (siehe [Messmethode](benchmark.md#messmethode)).

Die CSV hat eine Zeile pro Messung (Long-Format). Die Spalte `variant` unterscheidet CPU, GPU naiv und GPU optimiert:
```
width,height,megapixels,stage,variant,host_memory,median_ms,min_ms,max_ms,runs,gbps
640,512,0.33,gauss,cpu,-,8.2607,8.1435,11.1166,20,0.16
640,512,0.33,gauss,naive,pageable,0.0339,0.0328,0.0984,20,38.66
640,512,0.33,gauss,optimized,pageable,0.0245,0.0231,0.0540,20,53.51
```

**`profile`** führt die GPU-Pipeline genau einmal aus, ohne Warmup und ohne Wiederholungen. So bleiben die Berichte von Nsight klein, und jeder Kernel kommt genau einmal vor:
```
build\Release\thermal_pipeline.exe profile --variant naive
```
Mit `--variant optimized` läuft die optimierte Version. Mit `--variant all` laufen beide nacheinander, etwa um sie in einem Nsight-Bericht zu vergleichen. Erwartete Ausgabe bei `all`:
```
profile: Pipeline einmal ausgefuehrt (3840x2160, Variante naive)
profile: Pipeline einmal ausgefuehrt (3840x2160, Variante optimized)
```

### Profiling mit Nsight

Die Auswertung der Berichte steht in [Benchmark und Profiling](benchmark.md#profiling).

`nsys` und `ncu` liegen nach der Installation meist nicht im PATH. Dann nimmst du den vollen Pfad, z. B. `"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe"` bzw. `"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\ncu.bat"`.

Zeitachse mit Nsight Systems:
```
nsys profile --trace=cuda --output results/nsys/pipeline_naive build\Release\thermal_pipeline.exe profile --variant naive
```

Beide Varianten in einer Zeitachse:
```
nsys profile --trace=cuda --output results/nsys/pipeline_all build\Release\thermal_pipeline.exe profile --variant all
```

Bericht für den naiven Gauß mit Nsight Compute:
```
ncu --set full -k regex:gaussNaive -c 1 -o results/ncu/gauss_naive build\Release\thermal_pipeline.exe profile --variant naive
```

Die Kernel der optimierten Version heißen `gaussRowKernel`, `gaussColKernel`, `sobelTiledKernel`, `histogramSharedKernel` und `lutSharedKernel`. Bericht für den Sobel mit Kachel:
```
ncu --set full -k regex:sobelTiled -c 1 -o results/ncu/sobel_tiled build\Release\thermal_pipeline.exe profile --variant optimized
```

Alle 9 Kernel (naiv und optimiert) in einem Bericht. Daraus stammen die Vergleiche in [Benchmark und Profiling](benchmark.md#profiling):
```
ncu --set full -f -o results/ncu/pipeline_all build\Release\thermal_pipeline.exe profile --variant all
```
Zum Vergleichen in der Oberfläche: Seite *Details* → oben bei *Result* den naiven Kernel wählen → **Add Baseline** → bei *Result* den optimierten Kernel wählen. Blau ist dann der optimierte Kernel, grün die Baseline. Vor dem nächsten Paar: Pfeil neben *Add Baseline* → **Clear Baselines**.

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
