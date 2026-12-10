# Building this FastImp fork (qucs-ic)

Fork of https://github.com/ediloren/FastImp used as a submodule of
https://github.com/ariasensing/qucs-ic. Changes from upstream:

- the build scripts are executable (`util/config.guess`, fftw's `configure`);
- SuperLU and the bundled fftw-2.1.3 build with current GCC (gnu89) and
  autotools; build outputs are ignored by git;
- the FFT library is selectable (`FFT=`):
  - `mkl`: Intel oneMKL through its FFTW3 interface (default when `MKLROOT`
    is set); `MKL_STATIC=1` links MKL into the program;
  - `fftw3`: an FFTW 3 library (`FFTW3_LIBS`, default `-lfftw3`);
  - `bundled`: the original FFTW 2.1.3 (default without `MKLROOT`).

```
source /opt/intel/oneapi/setvars.sh        # MKLROOT (for FFT=mkl)
cd fastImp && make                         # [FFT=mkl|fftw3|bundled] [MKL_STATIC=1]
# -> fastImp/bin/<arch>/fastimp
```

Changing `FFT` needs a clean tree (`make clean` here and in `../pfft++`).
Use the GMRES + pFFT solver (`-d 2`, the default): `-d 1` and `-d 3` crash
in `Formulation::fillEqua_2a` (also upstream).
