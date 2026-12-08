#pragma once

// Befehl "verify": prüft die CPU-Referenz (Eigenschaftstests) und vergleicht die
// GPU-Kernel mit der CPU-Referenz.
// Rückgabe: 0 = alles OK, 1 = mindestens ein Test fehlgeschlagen, 2 = keine GPU.
int runVerify();
