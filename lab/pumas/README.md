# PUMAS reference for muons (phase 9)

`pumas_flux.txt`: vertical flux of muons transmitted by a mass of standard rock, computed
by PUMAS (muon transport Monte Carlo, V. Niess, <https://github.com/niess/pumas>, commit
`529976ef`). The kernel test `muons::pumas_comparison` compares the engine to this file,
without network.

To redo it (Ubuntu or WSL, a C compiler is enough):

```sh
git clone https://github.com/niess/pumas.git && cd pumas
git checkout 529976ef51bd420f37ec63b1d3f615784d35b626
gcc -O2 -std=c99 -Iinclude -Iexamples/pumas src/pumas.c examples/pumas/flux.c \
    <repository>/lab/pumas/transmission.c -lm -o transmission
./transmission > <repository>/lab/pumas/pumas_flux.txt
```

Fixed seed (2077): the file is redone identically on the same machine. Spectrum: GCCLY at
the vertical, i.e. the Guan et al. (2015) one used by the engine. Two energy loss modes:
`csda` (continuous, the engine's assumption) and `straggled` (Landau fluctuations, the full
physics without scattering).
