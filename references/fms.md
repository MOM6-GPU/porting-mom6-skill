# GPU work in FMS

Rules for porting FMS itself, such as the diag manager and the halo updates. They differ from the
MOM6 rules in places. Findings are for nvfortran 26.9 unless marked. Tags as in
`loop-constructs.md`.

Contents: 1 loops shared with the host · 2 errors without offload · 3 tests and style ·
4 compiler limits

## 1. Loops shared with the host

- A loop shared with the host uses `!$omp target teams loop collapse(n) if(on_device)`, the
  exception to the MOM6 rule (`loop-constructs.md` section 1): `distribute parallel do` with a false
  `if` ran the host loop 4 to 20 times slower `[run-verified]`. With a `reduction`, add
  `map(tofrom: var)` to the same directive, or the host result is lost. `teams loop` can't be used
  with Cray pointers. Never put one directly inside `!$OMP CRITICAL`: it runs on one thread.
- Copy a loop into a device version and an unchanged host version only when one loop can't serve
  both: it sits in `!$OMP CRITICAL`, it uses Cray pointers, or the shared form makes the host
  measurably slower. The host version keeps its OpenMP threading, and both must work in the same
  build. If the two would differ only in directives, the FMS maintainers prefer one include file
  with macros.

## 2. Errors without offload

A FATAL error for an unsupported device post must not fire in a build without offload, or with no
GPU visible, where the "device" loop simply runs on the host.

## 3. Tests and style

Add tests for each new device path, to both `Makefile.am` and `CMakeLists.txt`, including a run with
no device. Follow the FMS style guide (`CODE_STYLE.md` in the FMS repository).

## 4. Compiler limits

- Don't use `class(*)` data directly in a device loop: nvfortran gets its lower bounds, sections and
  copies wrong. Point a typed pointer at it with `p(1:,1:,1:) => field`, or pass it to a small
  routine with typed dummies.
- gfortran 13, which the FMS CI uses, rejects a component such as `fields(n)%buffer` in `map()`. Use
  an `associate` name.
- Don't use assumed-rank dummies (`dimension(..)`) or `select rank`. nvfortran has bugs with them.
  Use sequence association or one interface per rank.
