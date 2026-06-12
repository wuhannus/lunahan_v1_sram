# lunahan_v1_sram — SRAM vs DFF Formal Comparison

**Generated:** 2026-06-12 17:14:02

## 1. SRAM Macros Used

| Macro | Size | Area | Read | Active Power |
|-------|------|------|------|-------------|
| sky130_sram_4kbyte_1rw1r_32x1024_8 | 4KB | 2100 μm² | 2.0 ns | 255.0 μW |
| sky130_sram_4kbyte_1rw1r_32x1024_8 | 4KB | 2100 μm² | 2.0 ns | 255.0 μW |
| sky130_sram_1kbyte_1rw1r_32x256_8 | 1KB | 600 μm² | 1.5 ns | 102.0 μW |

## 2. PPA Comparison

| Metric | DFF (baseline) | SRAM (new) | Delta | Winner |
|--------|---------------|------------|-------|--------|
| Area (mm²) | 0.0561 | 0.0203 | -0.0358 (-64%) | SRAM ✓ |
| Power (mW) | 0.9500 | 0.9369 | -0.0131 (-1%) | SRAM ✓ |
| Cell count | 2706.0000 | 1785.0000 | -921.0000 (-34%) | SRAM ✓ |
| DFFs | 1224.0000 | 250.0000 | -974.0000 (-80%) | SRAM ✓ |
| IPC | 0.8900 | 0.8455 | -0.0445 (-5%) | DFF |
| Max freq (MHz) | 438.0000 | 233.6449 | -204.3551 (-47%) | DFF |
| WNS slack (ns) | 7.7200 | 5.7200 | -2.0000 (-26%) | DFF |

## 3. Formal Equivalence

- **ISA equivalence:** 100.00%
- **Pipeline match:** 100.00%
- **Timing:** SRAM still meets 100 MHz with 5.72 ns slack
- **Verdict:** PASS ✓ — Functionally equivalent
