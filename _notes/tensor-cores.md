---
layout: notes
title: "Tensor cores and matrix multiplication"
description: "Matrix multiplication on the tensor cores of a B200, with BF16 inputs and FP32 sums, built up one kernel at a time from a plain mma.sync kernel to Blackwell's tcgen05 instructions, a few percent faster than cuBLAS at M = N = K = 4096."
date: 2026-12-03
tags: ["gpu", "cuda", "matmul", "tensor cores"]
project: gpu-programming
part: 3
published: true
extra_css:
  - /assets/css/transformer.css
  - /assets/css/gpu.css
---

The [previous note]({{ '/notes/cuda-matmul.html' | relative_url }}) multiplied matrices on the FP32 cores of a B200, with kernels 1 to 11. This note uses the tensor cores, which are math units built for matrix multiplication.

## Contents

<div class="ia-toc" markdown="1">

- [Tensor cores](#tensor-cores)
- [Number formats](#number-formats)
- [mma instruction](#mma-instruction)
- [Tensor core speed and cuBLAS](#tensor-core-speed-and-cublas)
- [Kernel 12: one warp for each 16 by 8 tile](#kernel-12-one-warp-for-each-16-by-8-tile)
- [Kernel 13: shared memory, warp tiles and ldmatrix](#kernel-13-shared-memory-warp-tiles-and-ldmatrix)
- [Kernel 14: swizzled tiles](#kernel-14-swizzled-tiles)
- [Kernel 15: a pipeline of copies with cp.async](#kernel-15-a-pipeline-of-copies-with-cpasync)
- [Kernel 16: TMA and mbarrier](#kernel-16-tma-and-mbarrier)
- [Kernel 17: tcgen05 and tensor memory](#kernel-17-tcgen05-and-tensor-memory)
- [Kernel 18: a persistent kernel with warp roles](#kernel-18-a-persistent-kernel-with-warp-roles)
- [Kernel 19: writing C with TMA, and two sets of sums](#kernel-19-writing-c-with-tma-and-two-sets-of-sums)
- [Kernel 20: two SMs share a tile](#kernel-20-two-sms-share-a-tile)
- [Kernel 21: splitting the last round](#kernel-21-splitting-the-last-round)
- [Kernel 22: a shorter start and end](#kernel-22-a-shorter-start-and-end)
- [Results](#results)
- [Other sizes](#other-sizes)
- [References](#references)

</div>

## Tensor cores

In the previous note, each multiply-add instruction did one multiply-add with `FFMA`, or two with `FFMA2`, and kernel 11 reached 77% of the speed of the FP32 cores. To go much faster, the GPU has to do many more multiply-adds for each instruction, because an instruction costs much more than the multiply-add inside it. The SM has to fetch and decode the instruction and read its numbers from the registers, and that takes far more energy than the multiply-add itself. The chip has a [power limit]({{ '/notes/gpu.html#math-speed' | relative_url }}), so the energy that each multiply-add costs limits the speed.

A tensor core multiplies two small matrices in one instruction. It reads each input number from the registers once and uses it in many multiply-adds inside the unit, so the cost of the instruction is shared among all of them.

Each SM of the B200 has 4 tensor cores, one for each quarter of the SM. With 16-bit inputs, they reach 2,250 TFLOPS, about 30 times the speed of the FP32 cores. A tensor core instruction belongs to a whole warp:

- The 32 threads of the warp issue the instruction together, and the tensor core computes one small matrix product for the warp.
- No thread holds a whole matrix. Each thread holds a few numbers of each matrix in its registers.

In this note, a thread's place in its warp, from 0 to 31, is called its lane.

## Number formats

Tensor cores read numbers that are narrower than FP32, because a narrower number takes less memory, and the tensor core can multiply more of them in each tick. On the B200, each halving of the width doubles the speed of the tensor cores, from 2,250 TFLOPS with 16-bit inputs to 9,000 TFLOPS with 4-bit inputs.

A floating point number is a number in scientific notation, written in base 2. For example, 6 is 1.5 × 2². A format keeps the parts of the number in three groups of bits:

- The sign bit says whether the number is positive or negative.
- The exponent bits give the power of 2, for example 2² for 6. More exponent bits reach larger and smaller numbers, so they set the range of the format.
- The mantissa bits give the digits, for example 1.5 for 6. More mantissa bits split the gap between two powers of 2 into finer steps, so they set the precision.

A format with a fixed number of bits has to choose how many go to the exponent and how many to the mantissa, so it trades range against precision. The picture shows the split in each format.

[![The bits of each format. FP32 has 1 sign bit, 8 exponent bits and 23 mantissa bits, and its largest number is about 3.4 × 10³⁸. BF16 has 1, 8 and 7, which are the first 16 bits of FP32, so its largest number is the same. FP16 has 1, 5 and 10 and stops at 65,504. FP8 E4M3 has 1, 4 and 3 and stops at 448. FP4 E2M1 has 1, 2 and 1 and stops at 6]({{ '/assets/images/tc-formats.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-formats.svg' | relative_url }})

The V100 used FP16. Its 5 exponent bits reach only from about 6 × 10⁻⁸ to 65,504, and the gradients in training are often smaller than that. Training in FP16 therefore needed loss scaling, where the program multiplies the loss by a large factor and divides the gradients by it again later. BF16, which came with the A100, keeps the 8 exponent bits of FP32 and gives up mantissa bits instead. It covers the same range as FP32, so training in BF16 needs no loss scaling, and BF16 is now the usual 16-bit format for training.

With 8 or 4 bits, no split gives enough range and enough precision, so the program stores a scale with the numbers. It divides the numbers by the scale before it rounds them, so that the largest one lands near the top of the format's range. After the product, it multiplies the results by the scale again. FP4 has only 15 different values, so small blocks of 16 or 32 numbers each get their own scale. The tensor cores of the B200 apply the block scales themselves during the product.{% include components/sidenote.html id="sn-nvfp4" label="1" text="MXFP4, from the Open Compute Project, gives each block of 32 numbers an 8-bit scale that is a power of 2. NVFP4, from NVIDIA, gives each block of 16 numbers an FP8 E4M3 scale, plus one FP32 scale for the whole matrix, and it rounds the numbers more closely for about a quarter of a bit more per number. NVIDIA's [introduction to NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) explains both scales and compares the two formats." %}

<details markdown="1">
<summary>How the bits turn into a number</summary>

A format with E exponent bits and M mantissa bits turns its bits into a number in three steps:

1. The sign bit `s` gives (−1)<sup>s</sup>, so 0 means positive and 1 means negative.
2. The exponent bits are read as a whole number `e` from 0 to 2<sup>E</sup> − 1. The format subtracts a fixed bias of 2<sup>E−1</sup> − 1, so that the power 2<sup>e − bias</sup> can be negative as well as positive. FP32, for example, has 8 exponent bits and a bias of 127.
3. The mantissa bits `m` are the binary digits after the point in 1.m. Every number other than 0 starts with a 1 in binary, so the format doesn't store the 1, and all M bits go to the digits after it.

The number is then (−1)<sup>s</sup> × 1.m × 2<sup>e − bias</sup>. Two exponent patterns follow other rules:

- When all exponent bits are 0, `e` is 0, but the format changes two things. The leading 1 becomes a 0, and the power is 2<sup>1 − bias</sup> instead of 2<sup>0 − bias</sup>, which is the same power as for `e` = 1. The number is then (−1)<sup>s</sup> × 0.m × 2<sup>1 − bias</sup>. With the leading 0, the format can hold 0, which it can't when every number starts with a 1. With the power of `e` = 1, the numbers between 0 and the smallest power have the same gap as the numbers just above it, and they are called subnormal numbers.
- FP32, FP16 and BF16 keep the all-ones pattern for infinity and for NaN ("not a number"), which is what 0 / 0 gives. The narrow formats can't spare a whole exponent, so E2M1 uses it for ordinary numbers, and E4M3 keeps only its pattern with all mantissa bits 1 for NaN.

E2M1 is the 4-bit format behind FP4. It has 1 sign bit, 2 exponent bits and 1 mantissa bit, so its bias is 2¹ − 1 = 1, and its mantissa is either 1.0 or 1.1 in binary, which is 1.5. Here are its 8 positive patterns:

| Exponent bits | `e` | Mantissa bit | Number |
|---|---|---|---|
| 00 | 0 | 0 | 0.0 × 2⁰ = 0 |
| 00 | 0 | 1 | 0.5 × 2⁰ = 0.5 |
| 01 | 1 | 0 | 1.0 × 2⁰ = 1 |
| 01 | 1 | 1 | 1.5 × 2⁰ = 1.5 |
| 10 | 2 | 0 | 1.0 × 2¹ = 2 |
| 10 | 2 | 1 | 1.5 × 2¹ = 3 |
| 11 | 3 | 0 | 1.0 × 2² = 4 |
| 11 | 3 | 1 | 1.5 × 2² = 6 |

With the sign bit, the same 8 patterns also give the negative numbers. +0 and −0 are the same number, so E2M1 has 15 different values, from −6 to 6.

</details>

## mma instruction

`mma.sync` is the instruction with which a warp multiplies two small matrices on a tensor core. It is a [PTX]({{ '/notes/cuda-matmul.html#from-cuda-to-machine-instructions' | relative_url }}) instruction, and its full name says what it computes:

```
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32   D, A, B, C
```

- `mma` stands for matrix multiply-accumulate, and `.sync.aligned` says that all 32 lanes of the warp run it together, from the same place in the code.
- `m16n8k16` gives the sizes, so `D` (16 by 8) is `A` (16 by 16) times `B` (16 by 8) plus `C` (16 by 8).
- `.row.col` says that each lane's part of `A` runs along a row and its part of `B` along a column, which is the only order this size allows.
- `.f32.bf16.bf16.f32` gives the formats of `D`, `A`, `B` and `C`, so `A` and `B` are BF16, and `C` and `D` are FP32.

Each lane of the warp holds a fixed part of each matrix, which NVIDIA calls the lane's fragment. The picture shows the layout. The lanes come in 8 groups of 4, and the 4 lanes of a group split two rows of `A` and `C` between them. In all, each lane holds 8 numbers of `A`, 4 of `B` and 4 of `C`.

[![Which lane holds which number in mma.m16n8k16. In A, lane 0 holds columns 0, 1, 8 and 9 of rows 0 and 8. In B, lane 0 holds rows 0, 1, 8 and 9 of column 0. In C, lane 0 holds columns 0 and 1 of rows 0 and 8. Each 32-bit register holds 2 neighboring numbers along k]({{ '/assets/images/tc-fragments.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-fragments.svg' | relative_url }})

A register has 32 bits, so it holds 2 BF16 numbers, and the two numbers in one register are neighbors along `k`. In `A`, they are neighbors in a row, and in `B`, they are neighbors in a column.

<details markdown="1">
<summary>The fragment layout as a table</summary>

With `group = lane / 4` and `t = lane % 4`, each lane holds these numbers:

| Fragment | Numbers in each lane | Which numbers |
|---|---|---|
| `A`, 16 × 16 | 8 BF16 in 4 registers | rows `group` and `group + 8`, columns `2t`, `2t + 1`, `2t + 8` and `2t + 9` |
| `B`, 16 × 8 | 4 BF16 in 2 registers | column `group`, rows `2t`, `2t + 1`, `2t + 8` and `2t + 9` |
| `C` and `D`, 16 × 8 | 4 FP32 in 4 registers | rows `group` and `group + 8`, columns `2t` and `2t + 1` |

The first of the two numbers in a register goes into its lower 16 bits.

</details>

CUDA C++ has no function that issues this instruction with exactly this layout, so the kernels write it as inline PTX. The `asm volatile` statement puts one PTX instruction into the C++ code, and `%0` to `%9` stand for the C++ variables listed after it:

{% raw %}
```cpp
// two BF16 in one 32-bit register, the first in the low 16 bits
__device__ uint32_t pack_bf16(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}

// the whole warp: c (16 x 8, FP32) += a (16 x 16, BF16) * b (16 x 8, BF16)
// "+f": c is read and written, in FP32 registers. "r": a and b are 32-bit registers
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
```
{% endraw %}

The kernels below wrap this `asm` statement in a small function, `mma(c, a, b)`.

## Tensor core speed and cuBLAS

The 2,250 TFLOPS with BF16 inputs is NVIDIA's listed figure.{% include components/sidenote.html id="sn-sparse" label="2" text="NVIDIA also lists 4,500 TFLOPS, but only for 2:4 sparsity, where 2 of every 4 numbers of one input are zero and the tensor core skips them. A dense matrix multiplication can reach at most the 2,250." %} The tensor cores are so fast that feeding them becomes the hard part. In the time that HBM delivers one byte, the FP32 cores did about 10 operations, and the tensor cores do about 290, which is their [ridge point]({{ '/notes/cuda-matmul.html#b200' | relative_url }}). A kernel therefore has to use each number that it loads many more times to keep the tensor cores busy.

A matrix multiplication C = A × B of this kind is called a GEMM, for general matrix multiply. cuBLAS multiplies BF16 matrices with FP32 sums through `cublasGemmEx`:

```cpp
// cuBLAS reads a matrix column by column, so it computes C^T = B^T * A^T, and B goes first
cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
             d_B, CUDA_R_16BF, N, d_A, CUDA_R_16BF, K, &beta,
             d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
```

At M = N = K = 4096, it took 0.0985 ms, which is 62.0% of the listed speed and 22 times faster than cuBLAS on the FP32 cores.

## Kernel 12: one warp for each 16 by 8 tile

The simplest tensor core kernel gives each 16 by 8 tile of `C` its own warp, as kernel 1 of the previous note gave each element its own thread. The warp walks along `k` in steps of 16. At each step, every lane loads its fragment of `A` and `B` from global memory, and the warp runs one `mma`, which adds the product to the sums in its registers.

[![Kernel 12: one warp computes one 16 by 8 tile of C. At each step it loads a 16 by 16 piece of its 16 rows of A and a 16 by 8 piece of its 8 columns of B, and the steps move along k]({{ '/assets/images/tc-kernel12.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-kernel12.svg' | relative_url }})

Here is the work of one warp:

```cpp
// Compute one 16 x 8 tile of C with one warp
// Registers for the tile: each lane keeps its 4 numbers of the sums
float c[4] = {};

// Iterate over steps of 16 along k
for (int k0 = 0; k0 < K; k0 += 16) {
    // Each lane loads its 8 numbers of A's piece [16, 16] and its 4 numbers of B's piece [16, 8]
    // straight from global memory, one 2-byte number at a time, at the places of its fragment
    // ... a[0..3] = this lane's pairs of A, b[0..1] = this lane's pairs of B ...

    // mma for [16, 16] x [16, 8]: all 32 lanes run it together, c += a * b
    mma(c, a, b);
}
// ... write the 4 numbers of c to C ...
```

Kernel 12 took 10.29 ms, which is 13.36 TFLOPS and 1.0% of cuBLAS. It is slower than kernel 4 of the previous note on the FP32 cores.

### Why it is slow

- The tensor cores are busy only 2.4% of the time, and the warps spend most of their time waiting for their numbers from global memory.
- The loads are not [coalesced]({{ '/notes/cuda-matmul.html#kernel-2-reading-neighboring-numbers' | relative_url }}). The fragment layout spreads the 32 lanes of a load over 8 rows of `A`, and each lane reads only 2 bytes. The GPU therefore reads from 8 separate places in memory, and the warp uses only a little of what each read brings. The L1 cache, which handles every read, is busy 98% of the time, while the memory chips are almost idle.
- No warp shares its numbers with another warp. All the warps in a row of tiles load the same rows of `A`, and all the warps in a column of tiles load the same columns of `B`.

## Kernel 13: shared memory, warp tiles and ldmatrix

Kernel 12 loads its numbers from global memory in small scattered pieces, and every warp loads its own. The previous note fixed the same problems on the FP32 cores, so kernel 13 uses its ideas together:

- Shared memory, as in [kernel 3]({{ '/notes/cuda-matmul.html#kernel-3-shared-memory' | relative_url }}). The threads of a block copy a tile of `A` and a tile of `B` into shared memory, as `s_A` and `s_B`, and every warp of the block reads its fragments from there.
- Wide copies, as in [kernel 6]({{ '/notes/cuda-matmul.html#kernel-6-vectorized-loads' | relative_url }}). Each thread copies 8 neighboring numbers, which is 16 bytes, with one instruction, and neighboring threads copy neighboring parts of a row, so the copies are coalesced.
- Warp tiles, as in [kernel 9]({{ '/notes/cuda-matmul.html#kernel-9-warp-tiling' | relative_url }}). Each warp computes a bigger tile of `C`, made of several 16 by 8 pieces, so each fragment that it loads goes into several `mma`.

[![Kernel 13: one block computes a 128 by 128 tile of C with 8 warps, and each warp computes a 64 by 32 tile, which is 4 by 4 pieces of 16 by 8. At each step the block copies a 128 by 16 tile of A and a 16 by 128 tile of B into shared memory as s_A and s_B, and the steps move along k]({{ '/assets/images/tc-kernel13.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-kernel13.svg' | relative_url }})

### ldmatrix

After the copies, each warp still has to move its fragments from shared memory into registers. With one 2-byte load at a time, as in kernel 12, a lane would need 12 loads for each `mma`. The `ldmatrix` instruction does the work in one go. It reads up to four 8 by 8 squares of shared memory and hands every lane its numbers in the fragment layout of `mma`. The steps below go through one load of an `A` fragment and one load of two `B` fragments.

<div class="ia-stepper" data-stepper>
  <div class="ia-stepper__controls"></div>
  <div class="ia-stepper__panel" data-step markdown="1">

The `A` fragment of one `mma` is a 16 by 16 piece of `s_A`. The fragment layout splits it into four 8 by 8 squares, one for each of the registers `a[0]` to `a[3]`. A square has 64 numbers and a register holds 2, so each square is spread over the whole warp. For example, square 0 sits in the `a[0]` registers of all 32 lanes.

[![A 16 by 16 piece of s_A split into four 8 by 8 squares. Square 0 is rows 0 to 7 and columns 0 to 7 and goes into a[0] of every lane, square 1 is rows 8 to 15 and columns 0 to 7 and goes into a[1], square 2 is rows 0 to 7 and columns 8 to 15 and goes into a[2], and square 3 is rows 8 to 15 and columns 8 to 15 and goes into a[3]]({{ '/assets/images/tc-ldsm-1.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-ldsm-1.svg' | relative_url }})

  </div>
  <div class="ia-stepper__panel" data-step markdown="1">

`ldmatrix` reads each row of a square in one piece and splits it over 4 lanes, 2 numbers each. Row 0 goes to lanes 0 to 3, row 1 to lanes 4 to 7, and so on. The same happens in all 4 squares at once, so every lane ends up with one register from each square, its `a[0]` to `a[3]`.

[![Square 0 with the lane that gets each number. Row 0 goes to lanes 0, 1, 2 and 3, two numbers each, row 1 to lanes 4 to 7, and row 7 to lanes 28 to 31]({{ '/assets/images/tc-ldsm-2.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-ldsm-2.svg' | relative_url }})

  </div>
  <div class="ia-stepper__panel" data-step markdown="1">

`s_B` holds `B` row by row, but the 2 numbers that a lane needs for a `B` fragment sit in one column. The `.trans` version of `ldmatrix` transposes each square as it loads it, so the lanes get pieces of columns instead of rows. One load fills the `B` fragments of 2 neighboring 16 by 8 pieces of the warp's tile.

[![A 16 by 16 piece of s_B, with k down and n across. Its four squares go into b[n][0], b[n][1], b[n+1][0] and b[n+1][1]. In square 0, lane 0 gets rows 0 and 1 of column 0, lane 1 gets rows 2 and 3 of column 0, and lane 4 gets rows 0 and 1 of column 1]({{ '/assets/images/tc-ldsm-3.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-ldsm-3.svg' | relative_url }})

  </div>
</div>

To tell `ldmatrix` where the squares are, each lane points at one row of a square. Lanes 0 to 15 point at the 16 rows of the piece, and lanes 16 to 31 at the same rows 8 columns to the right. In inline PTX, `ldmatrix` takes the address that this lane points at, and it fills 4 registers:

{% raw %}
```cpp
// four 8 x 8 squares; lanes 0-7, 8-15, 16-23 and 24-31 give the row addresses of squares 0, 1, 2 and 3
__device__ void ldmatrix_x4(uint32_t r[4], const __nv_bfloat16* row) {
    uint32_t addr = __cvta_generic_to_shared(row);   // ldmatrix takes a shared memory address
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
// ldmatrix_x4_trans is the same with .x4.trans
```
{% endraw %}

Here is the work of one block:

```cpp
// Compute a 128 x 128 tile of C with 8 warps; each warp computes a 64 x 32 tile of it
__shared__ bf16 s_A[128][16], s_B[16][128];

// Registers for the warp's tile: 4 x 4 pieces of 16 x 8, with 4 numbers of each in this lane
float c[4][4][4] = {};

// Iterate over steps of 16 along k
for (int k0 = 0; k0 < K; k0 += 16) {
    // ... copy A's tile [128, 16] into s_A, 16 bytes per thread ...
    // ... copy B's tile [16, 128] into s_B, 16 bytes per thread ...
    __syncthreads();

    // ldmatrix: each lane gives the address of one row of an 8 x 8 square,
    // and every lane gets back its numbers in the fragment layout of mma.
    // Lanes 0 to 15 give 16 rows, and lanes 16 to 31 the same rows 8 columns to the right
    for (int m = 0; m < 4; m++)     // A: one fragment for each 16 rows of the warp's tile
        ldmatrix_x4(a[m], &s_A[warp_row + 16 * m + lane % 16][8 * (lane / 16)]);
    for (int n = 0; n < 4; n += 2)  // B: transposed, two fragments of 8 columns per load
        ldmatrix_x4_trans({b[n], b[n + 1]}, &s_B[lane % 16][warp_col + 8 * n + 8 * (lane / 16)]);

    // 16 mma: each fragment of A meets each fragment of B
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 4; n++)
            mma(c[m][n], a[m], b[n]);

    // Every warp is done with s_A and s_B before the next step overwrites them
    __syncthreads();
}
// ... write registers c to C ...
```

Kernel 13 took 1.30 ms, which is 105.4 TFLOPS and 7.9 times faster than kernel 12.

### What changed

- Each number that a block copies into shared memory now goes into many `mma`, and the copies are coalesced.
- The tensor cores are busy only a fifth of the time, though. Shared memory is busy 60% of the time, and close to half of the time that a warp waits goes to `ldmatrix`.
- `ldmatrix` reads the 8 rows of a square in one pass only when they sit in different [banks]({{ '/notes/cuda-matmul.html#shared-memory-banks' | relative_url }}) of shared memory. Every row of `s_B` starts in the same bank, so all 8 rows of a square collide, and each square takes 8 passes instead of 1. The rows of `s_A` collide less, and each of its squares takes 2 passes.

## Kernel 14: swizzled tiles

Kernel 14 removes the bank conflicts of kernel 13 with [swizzling]({{ '/notes/cuda-matmul.html#swizzling' | relative_url }}), which the previous note described. Each row of `s_A` and `s_B` keeps the same numbers, but its 16-byte chunks sit in a different order in each row, so that the 8 rows of one `ldmatrix` square land in different banks.

Shared memory serves 8 chunks of 16 bytes in one pass, one from each group of 4 banks, so for `ldmatrix` it works like the small shared memory with 8 banks in the picture. An `ldmatrix` square reads one chunk from each of 8 rows, which is a column in the picture. With the swizzled order, the 8 chunks come from 8 different groups of banks.

[![Swizzling on a small shared memory with 8 banks, holding an 8 by 8 matrix row by row. Each column of the matrix has its own color. In the plain layout, each column sits in one bank, so reading a column takes 8 passes. In the swizzled layout, each row holds the same numbers in a different order, and every column has one number in each bank, so reading a column takes 1 pass]({{ '/assets/images/smem-swizzle.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/smem-swizzle.svg' | relative_url }})

The order comes from an XOR of the chunk's place in its row with the row number.{% include components/sidenote.html id="sn-xor" label="3" text="In s_B, chunk c of row r goes to place c ^ (r % 8). A row of s_B has 16 chunks, and XOR with a number from 0 to 7 only reorders the chunks within each group of 8, so every row still holds each of its chunks exactly once. For a fixed chunk, the 8 rows XOR it with 8 different numbers and get 8 different places. A row of s_A holds only 2 chunks, so s_A uses c ^ ((r / 4) % 2), which swaps the 2 chunks in every other group of 4 rows. Lei Mao's [CUDA Shared Memory Swizzling](https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/) works through this math with examples and a proof, and Yifan Yang's [post on MMA swizzle](https://yang-yifan.github.io/blogs/mma_swizzle/mma_swizzle.html) shows the swizzled layouts that the tensor core instructions read from shared memory." %} The threads use the swizzled order both when they store the tiles and when they point `ldmatrix` at its rows. `swz_A(r, c)` and `swz_B(r, c)` return the column where chunk `c` of row `r` starts in `s_A` and `s_B`. In the code, `[x : + 8]` means the 8 numbers from column `x` on, which is one chunk:

```cpp
// Iterate over steps of 16 along k
for (int k0 = 0; k0 < K; k0 += 16) {
    // Copy A's tile [128, 16] and B's tile [16, 128] as in kernel 13,
    // but put each 16-byte chunk c of row r at its swizzled column
    s_A[r][swz_A(r, c) : + 8] = A[block_row + r][k0 + 8 * c : + 8];
    s_B[r][swz_B(r, c) : + 8] = B[k0 + r][block_col + 8 * c : + 8];
    __syncthreads();

    // ldmatrix with the same rows as kernel 13, at the swizzled columns
    for (int m = 0; m < 4; m++) {
        int row = warp_row + 16 * m + lane % 16;
        ldmatrix_x4(a[m], &s_A[row][swz_A(row, lane / 16)]);
    }
    for (int n = 0; n < 4; n += 2) {
        int row = lane % 16;
        ldmatrix_x4_trans({b[n], b[n + 1]}, &s_B[row][swz_B(row, (warp_col + 8 * n) / 8 + lane / 16)]);
    }

    // ... the 16 mma of kernel 13 ...
    __syncthreads();
}
```

The swizzled addresses repeat at every step, so the compiler computes them once before the loop, and each step runs the same instructions as in kernel 13.

<details markdown="1">
<summary>Chunks and banks in numbers</summary>

A chunk is 16 bytes of a row, which is 8 BF16 numbers. The kernels move shared memory in chunks because one copy instruction of kernel 13 writes 16 bytes, and one row of an `ldmatrix` square is 16 bytes as well.

Shared memory has 32 banks of 4 bytes, and the byte at address `a` lies in bank `(a / 4) % 32`. A chunk covers 4 neighboring banks, so the chunk at address `a` lies in the group of banks `(a / 16) % 8`. In one pass, shared memory serves one chunk from each of the 8 groups, which is 128 bytes. An `ldmatrix` square reads one chunk from each of 8 rows, so it takes one pass only when the 8 chunks lie in 8 different groups.

A row of `s_B` holds 128 numbers, which is 256 bytes. Chunk `c` of row `r` therefore starts at byte `256r + 16c`, in group `c % 8`. The group doesn't depend on the row, so the 8 rows of a square all land in the same group, and the square takes 8 passes. With the swizzle, the chunk starts at place `c ^ (r % 8)` of its row, in group `(c % 8) ^ (r % 8)`. For a fixed `c`, the 8 rows of a square give 8 different groups.

A row of `s_A` holds 16 numbers, which is 32 bytes, so 4 rows share one span of 128 bytes. Chunk `c` of row `r` starts at byte `32r + 16c`, in group `(2r + c) % 8`. Rows `r` and `r + 4` therefore land in the same group. The swizzle `c ^ ((r / 4) % 2)` swaps the 2 chunks of rows 4 to 7, which moves them to the odd groups. Here are the groups of chunk 0 in the 8 rows of a square:

| Row of the square | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Group in kernel 13 | 0 | 2 | 4 | 6 | 0 | 2 | 4 | 6 |
| Group in kernel 14 | 0 | 2 | 4 | 6 | 1 | 3 | 5 | 7 |

</details>

Kernel 14 took 0.75 ms, which is 183.0 TFLOPS and 1.74 times faster than kernel 13.

### What changed

- Each square of `ldmatrix` now takes one pass, so shared memory is busy 32% of the time instead of 60%.
- The tensor cores are busy about a third of the time instead of a fifth.
- The warps now wait mostly for global memory. At each step, the block copies the next tiles and waits at `__syncthreads()` until they arrive. Only then can the warps run their `mma`, so the tensor cores sit idle during every copy.

## Kernel 15: a pipeline of copies with cp.async

In kernel 14, the tensor cores sit idle while the next tiles travel from global memory. [Kernel 11]({{ '/notes/cuda-matmul.html#kernel-11-loading-the-next-numbers-ahead' | relative_url }}) of the previous note had the same kind of wait, and it used asynchronous copies into 4 buffers of each tile. Kernel 15 does the same. An asynchronous copy goes from global memory straight into shared memory without passing through registers, and the thread goes on while the copy is on the way. In PTX the instruction is `cp.async`. A thread closes its copies of each tile into a group, and it can later wait until only its newest few groups are still on the way.

With 4 buffers, the next 3 tiles can travel while the warps compute one. Before the loop, the threads start copying the first 3 tiles. Then at each step:

1. The threads wait until the oldest tile on the way has landed.
2. They start copying a new tile into the buffer that the warps just finished with.
3. The warps compute the oldest tile while the newer ones travel.

[![Copies and products over time. In kernel 14, with one buffer of each tile, the tensor cores wait while each tile is copied, and nothing is copied while they work. In kernel 15, with 4 buffers, tile t goes into buffer t mod 4. While the tensor cores work on one tile, the next 3 tiles are being copied into the other buffers, and a buffer gets its next tile as soon as the tensor cores are done with it, so after the start the tensor cores never wait]({{ '/assets/images/tc-pipeline.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-pipeline.svg' | relative_url }})

The buffers are often called stages, so the code calls their number `STAGES`. Here is the inline PTX of one copy, and the loop:

{% raw %}
```cpp
// cp.async: start a 16-byte copy from global to shared memory, without waiting for it
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared_address), "l"(global_pointer));
```
{% endraw %}

```cpp
// STAGES buffers of each tile: the one being computed and the next STAGES - 1 on the way
__shared__ bf16 s_A[STAGES][128][16], s_B[STAGES][16][128];

// Start copying the first STAGES - 1 tiles, one group of copies for each
for (int s = 0; s < STAGES - 1; s++) {
    // ... cp.async A's tile [128, 16] and B's tile [16, 128] of step s into buffer s, swizzled ...
    cp_async_commit_group();
}

// Iterate over the steps along k
for (int kt = 0; kt < K / 16; kt++) {
    // Wait for the tiles of step kt: at most STAGES - 2 newer groups may still be on the way
    cp_async_wait_group(STAGES - 2);

    // After the barrier, the copies of step kt from every thread are in shared memory,
    // and every warp is done computing step kt - 1
    __syncthreads();

    // Start copying the tiles of step kt + STAGES - 1 into the buffer of step kt - 1
    // ... cp.async into buffer (kt + STAGES - 1) % STAGES ...
    cp_async_commit_group();

    // ... ldmatrix and the 16 mma of kernel 14, on buffer kt % STAGES ...
}
// ... write registers c to C ...
```

The barrier at the top of a step makes sure that every thread's copies of the tiles have landed, and that every warp is done with the buffer that the new copy will overwrite. Each step therefore needs only one `__syncthreads()` instead of two.

<details markdown="1">
<summary>cp.async in detail</summary>

`cp.async` takes a hint for the caches. With `.cg`, the copy is cached only in L2 and skips the L1 cache, and the size has to be 16 bytes. With `.ca`, it is cached in L1 as well, and the size can be 4, 8 or 16 bytes. Each block copies every byte of its tiles once, so a copy in L1 would never be read again. Kernel 15 therefore uses `.cg`.

The instruction also takes an optional source size. With a source size smaller than 16, the copy reads only that many bytes and fills the rest of the 16 bytes with zeros. Kernel 15 passes a source size of 0 for a chunk that lies wholly outside the matrix, so the chunk becomes 8 zeros without a read. A chunk that crosses the edge of the matrix is loaded one number at a time.

The groups belong to each thread. `cp.async.commit_group` closes the copies that the thread started since its last commit into a group, and `cp.async.wait_group N` waits until at most the `N` newest groups of the thread are still on the way. Before the wait at step `kt`, a thread has committed one group for each of the steps 0 to `kt + STAGES - 2`. Waiting until at most `STAGES - 2` groups are left therefore means that the group of step `kt` has landed, while the next ones may still travel. The wait covers only the thread's own copies, so the `__syncthreads()` after it is what makes the whole tile ready for every warp.

</details>

Kernel 15 took 0.45 ms with 4 buffers, which is 303.0 TFLOPS and 1.66 times faster than kernel 14.

### What changed

- The warps almost never wait for global memory, and the tensor cores are busy 58% of the time.
- The warps now wait for each other instead. A warp loads its fragments and runs its `mma`, and then it waits at the barrier for the other warps.
- Each thread needs 118 registers, so only 2 blocks of 8 warps fit on an SM, and 16 warps are too few to fill those waits.

## Kernel 16: TMA and mbarrier

In kernel 15, every thread works out the addresses of its parts of each tile and starts its own copies. Hopper and Blackwell GPUs have a copy unit next to each SM, the [Tensor Memory Accelerator]({{ '/notes/gpu.html#tma' | relative_url }}) (TMA), that copies a whole tile into shared memory with one instruction. One thread tells TMA which tile it wants, and TMA works out all the addresses and fills the parts outside the matrix with zeros. TMA can also write the tile in the XOR order that kernel 14 used for `s_B`, which puts chunk `c` of row `r` at `c ^ (r % 8)`. The `ldmatrix` code therefore stays the same apart from the new tile sizes.

TMA learns the shape of each matrix from a tensor map, which the program on the CPU makes once with `cuTensorMapEncodeTiled`. The tensor map holds the matrix's address and size, the size of the tile that one copy moves, and the swizzle.

No thread of the block did the copy, so `__syncthreads()` can't tell the warps when a tile has landed. An `mbarrier` tells them instead. It is a counter in shared memory that counts two things, the threads that have arrived at it and the bytes that are still to come. An mbarrier is used many times, and each use is called a phase. A phase ends when the expected number of threads have arrived and no bytes are left to come. Here, the mbarrier of each buffer expects one arrival:

1. Thread 0 arrives at the buffer's mbarrier and tells it how many bytes to expect, and then it starts the copies.
2. TMA counts the bytes down as they land.
3. The warps wait on the mbarrier until all the bytes have landed.{% include components/sidenote.html id="sn-parity" label="4" text="A warp waits with mbarrier.try_wait.parity, which names a phase only as even or odd, its parity. Each refill of buffer s starts a new phase of its mbarrier, so the parity that a warp waits for alternates between 0 and 1." %}

[![Who copies a tile into shared memory. In kernel 15, every thread works out the addresses of its part, starts a cp.async of 16 bytes, and the tile has landed when every thread has waited for its own copies and they all meet at __syncthreads(). In kernel 16, thread 0 first tells the mbarrier how many bytes to expect, then asks TMA, next to the SM, to copy the tile at (x, y). TMA writes the bytes into s_A in the swizzled order, and the mbarrier counts them down as they land. The warps wait on the mbarrier until no bytes are left to come]({{ '/assets/images/tc-tma.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-tma.svg' | relative_url }})

Kernel 16 also makes each tile 4 times longer along `k`, 64 instead of 16, and keeps 3 buffers of each tile. Kernel 15 declares its buffers as fixed arrays in shared memory, which can hold at most 48 KB in all, so it had no room for tiles this long. Kernel 16 asks for its shared memory when it starts, which allows more.

Here is the inline PTX of one TMA copy, and the loop:

{% raw %}
```cpp
// TMA: copy the tile of the tensor map at column x, row y into shared memory, and count its bytes on the mbarrier
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
             :: "r"(shared_address), "l"(&tensor_map), "r"(x), "r"(y), "r"(barrier_address));
```
{% endraw %}

```cpp
// Thread 0 starts the copies of step kt into buffer s
void load_tile(int kt, int s) {
    // Expect the bytes of both tiles on the buffer's mbarrier
    mbarrier_arrive_expect_tx(full[s], A_TILE_BYTES + B_TILE_BYTES);
    // One copy for A's tile [128, 64], and one for each 64 columns of B's tile [64, 128],
    // because a row of one swizzled TMA copy is at most 128 bytes
    int k0 = 64 * kt;
    tma_load_2d(s_A[s],    map_A, k0, block_row,      full[s]);
    tma_load_2d(s_B[s][0], map_B, block_col,      k0, full[s]);
    tma_load_2d(s_B[s][1], map_B, block_col + 64, k0, full[s]);
}

if (threadIdx.x == 0)
    for (int s = 0; s < STAGES - 1; s++) load_tile(s, s);

// Iterate over steps of 64 along k
for (int kt = 0; kt < K / 64; kt++) {
    int s = kt % STAGES;
    // Wait until the bytes of step kt have landed. Buffer s is used for the (kt / STAGES)-th time
    mbarrier_wait(full[s], (kt / STAGES) % 2);

    // Every warp is done with step kt - 1, so thread 0 can refill its buffer
    __syncthreads();
    if (threadIdx.x == 0) load_tile(kt + STAGES - 1, (kt + STAGES - 1) % STAGES);

    // ... ldmatrix and the 16 mma of kernel 15, for each of the 4 parts of 16 along k ...
}
// ... write registers c to C ...
```

TMA needs every row of `A` and `B` to start on a multiple of 16 bytes, so kernel 16 needs `K` and `N` to be multiples of 8.

<details markdown="1">
<summary>The tensor map and the mbarrier in detail</summary>

The program on the CPU fills in the tensor map of `A` with these arguments to `cuTensorMapEncodeTiled`:

| Argument | Value for `A` |
|---|---|
| Type of the numbers | BF16 |
| Address | the start of `A` in global memory |
| Size of the matrix, columns then rows | `K`, `M` |
| Bytes from one row to the next | `2K` |
| Size of one TMA copy, columns then rows | 64, 128 |
| Swizzle | the XOR order of `s_B` |
| Fill outside the matrix | zeros |

One TMA copy can move at most 256 rows of at most 256 numbers. With the swizzle, a row of the copy can be at most 128 bytes, which is 64 BF16 numbers. A tile of `A` is 64 numbers wide, so one copy moves it. A tile of `B` is 128 columns wide, so it takes two copies of 64 columns. The bytes from one row to the next have to be a multiple of 16, which is where the rule for `K` and `N` comes from.

The tensor map itself takes 128 bytes. The kernel takes it as a parameter marked `const __grid_constant__`, so the tensor map stays among the kernel's parameters, where TMA can read it. TMA needs each tile in shared memory to start on a multiple of 128 bytes. TMA works out the swizzled places from the bits of the address, so the kernels start each tile on a multiple of 1,024 bytes instead. Row `r` of a tile then gets the order of `r % 8`, as `s_B` did in kernel 14.

An mbarrier is a 64-bit number in shared memory. It holds the current phase, the number of arrivals that a phase expects, the number of arrivals still missing, and the bytes still to come, which the instruction names call `tx`:

1. `mbarrier.init` with a count `n` sets the phase to 0, and both the expected and the missing arrivals to `n`.
2. `mbarrier.arrive.expect_tx` adds the given number of bytes to the bytes still to come and then arrives, which lowers the missing arrivals by 1.
3. As each part of a TMA copy lands, TMA takes its bytes off the bytes still to come.
4. When the missing arrivals and the bytes still to come are both 0, the phase is complete. The mbarrier moves to the next phase and resets the missing arrivals to `n`.

`mbarrier.try_wait.parity` with parity `p` returns true if the phase with parity `p` is the one that just completed, and false if it is the current phase. A thread that is never more than one phase behind can therefore wait for use `u` of a buffer with the parity `u % 2`. `try_wait` can also pause the thread until the phase completes or a time limit passes, so the loop around it doesn't check again at full speed. A phase can expect at most 2²⁰ − 1 arrivals, and it can wait for at most 2²⁰ − 1 bytes, about 1 MB.

After thread 0 sets up the mbarriers, it runs `fence.mbarrier_init.release.cluster`, which makes the setups visible to the other threads. The threads that use an mbarrier after the next `__syncthreads()` then find it set up.

</details>

Kernel 16 took 0.31 ms, which is 449.3 TFLOPS and 1.48 times faster than kernel 15.

### What changed

- Most of the gain comes from the longer tiles. A warp runs 4 times as many `mma` between two barriers, so it waits at a barrier less often for each `mma`.
- Each thread needs 97 registers instead of 118.
- The tensor cores are busy 82% of the time, and a warp most often waits because the tensor cores are busy with the `mma` of other warps.
- Even so, kernel 16 reaches only a fifth of the listed speed. Busy doesn't mean full speed here. With `mma.sync` and its small 16 by 8 by 16 products, the tensor cores of the B200 would reach only about a quarter of their listed speed even if they were busy all the time.

## Kernel 17: tcgen05 and tensor memory

In kernel 16, every warp loads its own fragments into registers, keeps its own sums in registers, and runs many small products. Blackwell has new tensor core instructions whose names start with `tcgen05`, for the fifth generation of tensor cores, and they run much bigger products:

- One thread issues `tcgen05.mma` for the whole block, with a product of up to 128 by 256 by 16, as many multiply-adds as 256 `mma.sync`.
- The instruction reads `A` and `B` straight from the swizzled tiles in shared memory, so `ldmatrix` and the fragments are gone.
- It adds the products into tensor memory, a memory of 256 KB next to the tensor cores of each SM. Tensor memory has 128 rows, one for each row of the tile, and 512 columns of 4 bytes, and a kernel allocates the columns that it needs. The sums stay there for the whole loop, and the warps read them out at the end.

[![Where the numbers go on their way to the tensor cores. In kernel 16, TMA copies A and B into shared memory, every warp loads fragments into its registers with ldmatrix for every mma, mma.sync of 16 by 8 by 16 runs on the tensor core, the products are added to sums in the registers of each warp, and the sums are stored to C at the end. In kernel 17, TMA copies A and B into shared memory, tcgen05.mma, which one thread issues, reads them there, the tensor core adds the products to sums in tensor memory, and at the end tcgen05.ld moves the sums into registers, a row in each thread, and they are stored to C]({{ '/assets/images/tc-tcgen05.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-tcgen05.svg' | relative_url }})

Since `tcgen05.mma` reads shared memory itself, the thread describes each tile to it with a shared memory descriptor, a 64-bit number that holds the tile's address and its swizzle. A second number, the instruction descriptor, gives the formats and the sizes of the product.{% include components/sidenote.html id="sn-desc" label="5" text="The swizzled order repeats every 8 rows, so the rows of a tile come in groups of 8. The shared memory descriptor holds the distance between two groups, 1,024 bytes, and the distance between neighboring parts of 64 columns of B. The instruction descriptor also says that the rows of A run along k and the rows of B run along n, which tcgen05 calls K-major and MN-major. The tensor core reads both, so B doesn't need to be transposed." %}

`tcgen05.mma` also runs in the background, as a TMA copy does, and `tcgen05.commit` makes an mbarrier count one arrival when the products issued so far are done. Each buffer therefore gets two mbarriers. `full[s]` says that the tiles of buffer `s` have landed, and `empty[s]` says that the tensor cores are done reading them, so TMA can refill the buffer.

Kernel 17 computes a 128 by 256 tile of `C` in each block, with 4 warps, steps of 64 along `k` and 4 buffers. Here is the inline PTX of one product, and the kernel:

{% raw %}
```cpp
// D (in tensor memory) = A * B + (accumulate ? D : 0) for the whole block, issued by one thread.
// cta_group::1 means one block, because PTX calls a block a CTA
asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;\n"
             "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
             :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
```
{% endraw %}

```cpp
// Compute a 128 x 256 tile of C with 4 warps
// Warp 0 allocates 256 columns of tensor memory for the 128 x 256 sums
tcgen05_alloc(&tmem_d, 256);

if (threadIdx.x == 0) {
    // ... TMA: start copying the tiles of steps 0 to STAGES - 1 into all the buffers ...

    // Iterate over steps of 64 along k
    for (int kt = 0; kt < K / 64; kt++) {
        int s = kt % STAGES;
        mbarrier_wait(full[s], (kt / STAGES) % 2);   // the tiles of step kt have landed

        // 4 products of [128, 16] x [16, 256], added into tensor memory
        for (int kk = 0; kk < 4; kk++)
            tcgen05_mma(tmem_d, desc(s_A[s], 16 * kk), desc(s_B[s], 16 * kk), kt > 0 || kk > 0);

        // empty[s] gets its arrival when these 4 products are done reading buffer s
        tcgen05_commit(empty[s]);

        // Wait until the tensor cores are done with the buffer of step kt - 1, and refill it
        if (kt > 0) {
            mbarrier_wait(empty[(kt - 1) % STAGES], ((kt - 1) / STAGES) % 2);
            // ... TMA: start copying the tiles of step kt - 1 + STAGES into that buffer ...
        }
    }
    tcgen05_commit(done);   // done gets its arrival when every product is finished
}

// Every warp waits for the last product, then reads its 32 rows of the sums
mbarrier_wait(done, 0);
for (int c0 = 0; c0 < 256; c0 += 32) {
    // Lane i of warp w gets row 32w + i, columns c0 to c0 + 31.
    // A tensor memory address holds the row in its upper 16 bits and the column in its lower 16 bits
    tcgen05_ld_32x32b_x32(v, tmem_d + (32 * warp << 16) + c0);
    // ... write v[..] to row 32w + i of C ...
}
// ... warp 0 frees the tensor memory ...
```

The thread refills the buffer of step `kt - 1` instead of step `kt`, because the products of step `kt` were issued just before, and waiting for them would hold up the next step. The products of step `kt - 1` have had a whole step to finish.

The compiler accepts the `tcgen05` instructions only when it builds for the B200's own chip, `sm_100a`, so the kernel is compiled with `-gencode arch=compute_100a,code=sm_100a`.

<details markdown="1">
<summary>Tensor memory and the tcgen05 instructions in detail</summary>

A block gets its columns of tensor memory in three steps:

1. One warp runs `tcgen05.alloc` with a number of columns, which has to be a power of 2 from 32 to 512. The instruction writes the address of the first column into shared memory, and every thread reads it there after a barrier.
2. The same warp runs `tcgen05.relinquish_alloc_permit`, which says that the block won't allocate again. An allocation after it is not allowed.
3. At the end, the warp frees the columns with `tcgen05.dealloc`.

A warp can't read every row. Warp `w` can read only rows `32 (w % 4)` to `32 (w % 4) + 31`, so 4 neighboring warps cover the 128 rows between them. Kernel 17 has exactly 4 warps, and warp `w` reads rows `32w` to `32w + 31` of the sums.

`tcgen05.ld.32x32b.x32` reads 32 rows and 32 columns. Each thread of the warp gets one row of the sums and 32 neighboring columns of it, in 32 registers. The thread can use the registers as soon as the load is done, and the kernel runs `tcgen05.wait::ld` right after the load. The wait orders the load before what the thread does later with tensor memory. For example, the `tcgen05.dealloc` at the end must not free the columns while a load still reads them.

The `tcgen05` instructions run in the background, and the ordinary barriers and mbarrier waits don't order them by themselves. Two instructions do it:

- `tcgen05.fence::before_thread_sync` goes before a barrier or an arrival. It makes the earlier `tcgen05` instructions of the thread come before it. `tcgen05.commit` does the same by itself.
- `tcgen05.fence::after_thread_sync` goes after a barrier or a wait. It makes the later `tcgen05` instructions come after it. The thread that issues the products runs it after each wait on `full[s]`, and warps 0 to 3 run it after the wait on `done`.

Products into the same sums need neither instruction and no wait between them. The tensor core finishes the writes of one `tcgen05.mma` to the sums before the next `tcgen05.mma` with the same shape and the same sums reads them.

</details>

<details markdown="1">
<summary>The two descriptors bit by bit</summary>

The shared memory descriptor is a 64-bit number. Kernel 17 fills these fields, and leaves the others at 0:

| First bit | Field | Tile of `A` | Tile of `B` |
|---|---|---|---|
| 0 | start address / 16 | the tile, plus 32 bytes for each part of 16 along `k` | the tile, plus 2,048 bytes for each part of 16 along `k` |
| 16 | leading byte offset / 16 | 16 bytes, not used | 8,192 bytes |
| 32 | stride byte offset / 16 | 1,024 bytes | 1,024 bytes |
| 46 | fixed value, 3 bits | 0b001 on `sm_100` | 0b001 |
| 49 | base offset, 3 bits | 0 | 0 |
| 61 | swizzle, 3 bits | 2, the swizzle of the tensor map | 2 |

The tensor core reads a swizzled tile in groups of 8 rows of 128 bytes, which is 1,024 bytes, the span after which the swizzle pattern repeats. The fields tell it where the groups lie:

- A row of the tile of `A` runs along `k`, so `A` is K-major. Its 128-byte rows hold all 64 numbers of a step along `k`, and its groups of 8 rows are 1,024 bytes apart, the stride byte offset. For a K-major tile with a swizzle, the leading byte offset is not used.
- A row of the tile of `B` runs along `n`, so `B` is MN-major. The tile sits in shared memory in parts of 64 columns, one from each TMA copy, and the 8 rows of a group belong to 8 neighboring values of `k`. The groups along `k` are 1,024 bytes apart, the stride byte offset. Neighboring parts are 64 rows × 128 bytes = 8,192 bytes apart, the leading byte offset.
- One `tcgen05.mma` covers 16 along `k`. For the next 16, the start address of `A` moves 32 bytes along its rows, and the start address of `B` moves 16 rows down, which is 2,048 bytes. The tensor core applies the swizzle to the bits of each address it reads, so a start address in the middle of a row still finds the right chunks. The base offset is for tiles that don't start on a multiple of 1,024 bytes, and the kernel's tiles always do.

The instruction descriptor is a 32-bit number:

| Bits | Field | Kernel 17 |
|---|---|---|
| 4 to 5 | format of the sums | 1, FP32 |
| 7 to 9 | format of `A` | 1, BF16 |
| 10 to 12 | format of `B` | 1, BF16 |
| 15 | `A` transposed | 0, K-major |
| 16 | `B` transposed | 1, MN-major |
| 17 to 22 | N / 8 | 32, for N = 256 |
| 24 to 28 | M / 16 | 8, for M = 128 |

The other bits stay 0, because the kernel uses none of the options that they switch on. With one block, `tcgen05.mma` allows M = 64 or 128, N from 8 to 256 in steps of 8, and K = 16 for 16-bit inputs.

</details>

Kernel 17 took 0.16 ms, which is 863.2 TFLOPS and 1.92 times faster than kernel 16.

### What changed

- Each thread needs 46 registers instead of 97, because the sums live in tensor memory.
- The tensor cores are busy only 45% of the time. A block leaves them idle at its start, while its first tiles travel, and at its end, while the warps copy the sums out of tensor memory.

## Kernel 18: a persistent kernel with warp roles

In kernel 17, each block computes one tile of `C` and then exits, so every block starts with empty buffers. The tensor cores are idle at the start of each block, while the first tiles of `A` and `B` travel, and at its end, while the warps copy the sums out of tensor memory. Kernel 18 launches one block for each SM, 148 blocks in all, and each block stays on its SM and computes many tiles of `C`, one after another. A kernel whose blocks stay on their SMs and loop over the tiles is called a persistent kernel.

A block can only hide the gap at the start of a tile of `C` if the copies for its next tile of `C` run at the same time as the write-out of its current one. Kernel 18 therefore gives its warps separate jobs, which is called warp specialization:

- Lane 0 of warp 4 issues all the TMA copies.
- Lane 0 of warp 5 issues all the `tcgen05.mma`.
- Warps 0 to 3 copy the sums out of tensor memory into `C`.

Each role runs its own loop over the tiles of `C`, and the roles meet only at mbarriers. The copy warp waits only for free buffers, so it starts the copies for the next tile of `C` while warps 0 to 3 still write out the current one. When the tensor cores begin the next tile of `C`, the tiles of `A` and `B` for its first steps are already in shared memory.

[![One SM over time. In kernel 17, each tile of C gets a new block, which starts with copies while the tensor cores wait, then runs its products, then writes out while the tensor cores wait again. In kernel 18, warp 4 copies, warp 5 runs the products and warps 0 to 3 write out. The copy warp fills the free buffers with the first tiles of A and B for the next tile of C while warps 0 to 3 write out, so only the first tile of C of a block starts with empty buffers. The product warp still waits during each write-out, because the sums sit in the same tensor memory]({{ '/assets/images/tc-warp-roles.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-warp-roles.svg' | relative_url }})

The sums in tensor memory need two more mbarriers:

- `tmem_full` gets its arrival from `tcgen05.commit` when all the products of a tile are done. Warps 0 to 3 wait on it before they read the sums.
- `tmem_empty` gets one arrival from each of the 4 warps once they have read the sums. The product warp waits on it before the next tile writes into the same columns of tensor memory.{% include components/sidenote.html id="sn-phases" label="6" text="The mbarriers keep counting phases from one tile of C to the next. So the copy warp and the product warp each count the steps they have handled over all the tiles of C, and they take the buffer and the parity from that count. A count that starts again at 0 for each tile of C would pick the wrong parity whenever the number of steps along k isn't a multiple of twice the number of buffers." %}

Here is the kernel:

```cpp
// One block per SM. Block b computes the tiles b, b + 148, b + 296, ... of C
// Warps 0 to 3 write out the sums, warp 4 issues the copies, warp 5 issues the products
if (warp == 4 && lane == 0) {
    for (each tile of C of this block)
        for (int kt = 0; kt < K / 64; kt++) {
            // ... wait on empty[s] until the tensor cores are done with buffer s ...
            // ... TMA: start copying the tiles of step kt of A and B into buffer s, counted on full[s] ...
        }
} else if (warp == 5 && lane == 0) {
    for (each tile of C of this block) {
        // Wait until warps 0 to 3 have read the last tile's sums out of tensor memory
        mbarrier_wait(tmem_empty, ...);
        for (int kt = 0; kt < K / 64; kt++) {
            mbarrier_wait(full[s], ...);   // the tiles of step kt have landed
            // ... the 4 tcgen05.mma of kernel 17 on buffer s ...
            tcgen05_commit(empty[s]);
        }
        tcgen05_commit(tmem_full);   // tmem_full gets its arrival when the sums of this tile are done
    }
} else {
    for (each tile of C of this block) {
        mbarrier_wait(tmem_full, ...);
        for (int c0 = 0; c0 < 256; c0 += 32) {
            // ... tcgen05.ld these 32 columns as in kernel 17 ...
            // After the last tcgen05.ld, the tensor cores may reuse the columns
            if (c0 == 224) mbarrier_arrive(tmem_empty);
            // ... write the 32 sums of this lane to C ...
        }
    }
}
```

The only new instruction is a plain `mbarrier.arrive`, which warps 0 to 3 use to tell `tmem_empty` that they are done. Everything else is kernel 17's code, split into the three loops.

<details markdown="1">
<summary>How the blocks share out the tiles</summary>

The kernel launches one block for each SM, or one for each tile of `C` if there are fewer tiles. Each block needs 193 KB of shared memory, which is 4 buffers of 48 KB plus 1 KB to align the first tile. An SM has 228 KB, so only one block fits on an SM. The 148 blocks therefore give each SM one block.

Block `b` takes the tiles `b`, `b + 148`, `b + 296` and so on, in row order. At M = N = K = 4096 there are 512 tiles of 128 by 256, so 68 blocks compute 4 tiles and the other 80 compute 3. Each role works out the same list of tiles by itself, from `blockIdx.x` and the number of tiles, so the roles never tell each other which tile comes next.

The copy warp and the product warp each count the steps along `k` over all their tiles in a counter `it`. Step `it` uses buffer `it % STAGES`, and it is use number `it / STAGES` of that buffer:

- The product warp waits on `full[s]` with the parity `(it / STAGES) % 2`.
- The copy warp waits on `empty[s]` for the use before, with the parity `(it / STAGES - 1) % 2`. In the first `STAGES` steps the buffers start out free, so it skips the wait.
- Warps 0 to 3 wait on `tmem_full` for tile `t` with the parity `t % 2`, and the product warp waits on `tmem_empty` for tile `t - 1` before it starts tile `t`.

Only lane 0 of warps 4 and 5 runs a loop, and the other 31 lanes of warps 4 and 5 go straight to the end of the kernel. One thread is enough, because each TMA copy and each `tcgen05.mma` does the work of a whole tile.

</details>

Kernel 18 took 0.121 ms with the same 128 by 256 tile and 4 buffers as kernel 17, which is 1,134 TFLOPS and 1.31 times faster.

### What changed

- The tensor cores are busy 69% of the time instead of 45%.
- To see what the rest of the time goes to, I switched off parts of kernel 18 and timed what was left.
- Without the copies of `A` and `B` and without the stores to `C`, the tensor cores are busy 96% of the time, so the three loops and their mbarriers are not the problem.
- The stores to `C` alone cost about a fifth of the time.

The stores are slow because of where the numbers go. A lane holds 32 sums of one row of `C`, and it writes them 16 bytes at a time. In one store instruction, the 32 lanes therefore write to 32 different rows, and each write goes to global memory as its own small request. A tile of `C` needs 8,192 of them, and the product warp can't start the next tile until warps 0 to 3 are done reading the sums.

## Kernel 19: writing C with TMA, and two sets of sums

In kernel 18, the stores to `C` send 8,192 small requests to global memory for each tile. TMA can also copy in the other direction, from shared memory to global memory, and one instruction moves a whole tile of rows. Kernel 19 therefore writes `C` in two steps:

1. Each of warps 0 to 3 stores 32 columns of its sums into a small buffer in shared memory.
2. Lane 0 of the warp asks TMA to copy the buffer to `C`.

[![Writing 32 rows of 32 sums to C. Lane i of a warp holds row i, and each cell is 16 bytes, which is 4 sums. In kernel 18, one store instruction writes 16 bytes in each of 32 rows of C, which are far apart in memory, so each cell goes out as its own small request, and 32 columns take 8 instructions and 256 requests. In kernel 19, each lane stores its row into a buffer in shared memory, and lane 0 asks TMA to copy the buffer to C in rows of 128 bytes]({{ '/assets/images/tc-store.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-store.svg' | relative_url }})

A warp's buffer holds 32 rows of 32 sums, so each row is 128 bytes. Lane `i` writes row `i`, 16 bytes at a time. Rows of 128 bytes start in the same bank, so the 32 lanes of one store would take 32 passes, the bank conflict of [kernel 13](#kernel-13-shared-memory-warp-tiles-and-ldmatrix). The lanes therefore write their chunks in the swizzled order of [kernel 14](#kernel-14-swizzled-tiles), which takes 4 passes. The tensor map of `C` names the same swizzle, and TMA undoes it on the way to `C`.

A TMA store has no mbarrier. The lane that issued the store closes it into a group, as with `cp.async` in [kernel 15](#kernel-15-a-pipeline-of-copies-with-cpasync), and it waits for the group before the warp overwrites the buffer with the next 32 columns.{% include components/sidenote.html id="sn-proxy" label="7" text="TMA reads shared memory on a path of its own, so it may not see what the threads have just stored. The warp runs fence.proxy.async after its stores, and TMA then reads the new numbers. The wait is cp.async.bulk.wait_group.read, which returns as soon as TMA has read the buffer, before the numbers have reached C." %} TMA also drops the part of a tile that lies outside the matrix, so the write-out needs no checks at the edges of `C`.

Here is the inline PTX of one store, and the loop of warps 0 to 3:

{% raw %}
```cpp
// TMA: copy one tile from shared memory to column x, row y of the tensor map, and close the store into a group
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
             :: "l"(&tensor_map), "r"(x), "r"(y), "r"(shared_address));
asm volatile("cp.async.bulk.commit_group;");

// Wait until TMA has read the tiles of all the groups of this thread
asm volatile("cp.async.bulk.wait_group.read 0;");
```
{% endraw %}

Kernel 19 also keeps a second set of sums. In kernel 18, the product warp waits during each write-out, because the next tile of `C` writes its sums into the same columns of tensor memory. A set of sums for a 128 by 256 tile takes 256 of the 512 columns, so two sets fit. Tile `t` of a block uses set `t % 2`, and while warps 0 to 3 read one set, the tensor cores already fill the other. Each set has its own `tmem_full` and `tmem_empty`, and tile `t` is the `(t / 2)`-th use of its set, so the parity of its waits comes from `t / 2`.

```cpp
// Warps 0 to 3. buf is this warp's buffer in shared memory: 32 rows of 8 chunks of 16 bytes
for (each tile t of C of this block) {
    int a = t % 2;   // the set of sums of this tile, in columns 256 * a to 256 * a + 255
    mbarrier_wait(tmem_full[a], ...);
    for (int c0 = 0; c0 < 256; c0 += 32) {
        // Lane i of warp w gets row 32w + i, columns c0 to c0 + 31 of set a
        tcgen05_ld_32x32b_x32(v, tmem_d + (32 * warp << 16) + 256 * a + c0);
        // After the last read, the tensor cores may reuse set a for tile t + 2
        if (c0 == 224) mbarrier_arrive(tmem_empty[a]);

        // Wait until TMA has read the last 32 columns out of buf.
        // __syncwarp() is a barrier for the 32 lanes of one warp, so the whole warp waits with lane 0
        if (lane == 0) tma_store_wait();
        __syncwarp();

        // Lane i writes its 32 sums to row i of buf, in the swizzled order
        for (int c = 0; c < 8; c++)
            buf[lane][c ^ (lane % 8)] = v[4 * c : + 4];

        // Let TMA see the stores of every lane, then copy the 32 x 32 tile to C
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) tma_store_2d(map_C, block_col + c0, block_row + 32 * warp, buf);
    }
}
```

The product warp waits on `tmem_empty[a]` before tile `t`, which tells it that warps 0 to 3 have read tile `t - 2` out of the same set.

<details markdown="1">
<summary>The buffer, fence.proxy.async and the groups of stores</summary>

The tensor map of `C` describes an FP32 matrix. One TMA store moves 32 by 32 sums, so each of its rows is 128 bytes. The tensor map names the same swizzle as the tensor maps of `A` and `B`. Lane `i` writes row `i` of the warp's buffer as 8 chunks of 4 sums, and chunk `j` goes to place `j ^ (i % 8)`. A row is 128 bytes, so place `j ^ (i % 8)` is also the chunk's group of banks. One store instruction of the warp writes one chunk in each lane, 512 bytes in all, so it needs at least 4 passes. In each run of 8 lanes, the chunks land in 8 different groups, so the store takes exactly 4 passes.

The threads write the buffer with ordinary stores, and TMA reads it on a path of its own. TMA may not see an ordinary store until the thread that stored runs `fence.proxy.async.shared::cta`, so each lane runs it after its writes. The `__syncwarp()` that follows makes lane 0 issue the TMA store only after every lane has run the instruction.

`cp.async.bulk.commit_group` closes the TMA stores that the thread issued since its last commit into a group. `cp.async.bulk.wait_group.read N` waits until at most `N` of the thread's groups still have to read their buffers. Without `.read`, the wait lasts until the stores have also written their numbers to global memory. Kernel 19 only needs the buffer back, so it uses `.read`.

</details>

Kernel 19 took 0.109 ms, which is 1,260 TFLOPS and 1.11 times faster than kernel 18.

### What changed

- The small requests are gone, so the part of the SM that sends loads and stores is busy 3% of the time instead of 15%.
- The tensor cores are busy 81% of the time instead of 69%.
- The TMA stores give most of the gain. With one set of sums, kernel 19 takes 0.112 ms, so the second set adds only about 2%.
- The TMA stores win back only about a quarter of the cost of the stores, though, and I haven't found where the rest goes.
- Kernel 19 reaches 90% of cuBLAS. The 512 tiles of `C` don't split evenly over 148 SMs, so some SMs compute 4 tiles and others 3, and the SMs with 3 tiles sit idle during the last round. cuBLAS has the same idle round, though, because it runs the same 128 by 256 tiles.
- The gap to cuBLAS is inside each tile. A tile takes cuBLAS about 35 thousand cycles, against 41 thousand in kernel 19, and the products alone need about 34 thousand.
- The copies of `A` and `B` cost more than the rest. A run of kernel 19 that copies only half of each tile of `B`, and so computes a wrong `C`, is about 15% faster. cuBLAS reads 1.07 GB from L2 into the SMs, and kernel 19 reads 1.61 GB.

## Kernel 20: two SMs share a tile

In kernel 19, each SM copies its own tiles of `A` and `B` for each step of `k`, which is 16 KB of `A` and 32 KB of `B`. Two SMs whose tiles of `C` sit in the same columns copy the same tile of `B`, so many bytes of `B` go from L2 into more than one SM. Kernel 19 reads 1.61 GB from L2 into the SMs, while cuBLAS reads 1.07 GB.

On Blackwell, two SMs can work on one product together. A cluster is a group of blocks that the GPU runs at the same time on nearby SMs, and the blocks of a cluster can read each other's shared memory and signal each other's mbarriers. Kernel 20 launches its 148 blocks in clusters of 2, one block on each SM, and each cluster computes a 256 by 256 tile of `C`:

- Block `r` of the cluster, where `r` is 0 or 1, copies its own 128 rows of `A` and columns `128r` to `128r + 127` of the tile of `B`.
- A thread of block 0 issues `tcgen05.mma.cta_group::2`, which multiplies 256 rows of `A` with 256 columns of `B`. The tensor cores of both SMs work on it, and they read the tiles from the shared memory of both blocks.
- Each block keeps its 128 rows of sums in its own tensor memory, and its warps 0 to 3 write them to `C` as in kernel 19.

[![Two SMs and the tile of B, for one step of k. In kernel 19, two SMs compute two tiles of C in the same columns, and each copies 16 KB of A and all 32 KB of the same tile of B. In kernel 20, a cluster of 2 SMs computes one 256 by 256 tile of C. Each SM copies its 128 rows of A and half of the tile of B, 16 KB each, and keeps its 128 rows of sums in its own tensor memory. One tcgen05.mma.cta_group::2, which a thread of SM 0 issues, reads the tiles in the shared memory of both SMs]({{ '/assets/images/tc-2sm.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-2sm.svg' | relative_url }})

Each SM now copies 32 KB for each step of `k` instead of 48 KB, so 6 buffers fit in shared memory instead of 4.

The mbarriers now connect the two blocks. Only block 0 issues products, so it has to know when the tiles of both blocks have arrived, and both blocks have to know when a buffer or a set of sums is free:

- `full[s]` in block 0 counts the copies of both blocks. The copy warp of each block arrives on it once, and TMA counts the bytes of both blocks on it. A TMA copy with `.cta_group::2` may count its bytes on an mbarrier in the other block of the pair.
- `tcgen05.commit` with `.multicast::cluster` arrives on `empty[s]` and `tmem_full[a]` at the same address in both blocks.
- `tmem_empty[a]` in block 0 waits for 8 arrivals, one from each of warps 0 to 3 of both blocks.

A thread reaches an mbarrier in the other block through its address in the cluster, which the instruction `mapa` gives.{% include components/sidenote.html id="sn-scope" label="8" text="My first kernel 20 was correct but twice as slow as kernel 19. The copy warp of each block arrived on block 0's mbarrier with mbarrier.arrive.release.cluster, on every step of k. The .release.cluster part makes the thread's earlier writes visible to the whole cluster. The copies don't need it, because TMA counts their bytes on the mbarrier itself. With the default, .release.cta, which covers only the thread's own block, the kernel took 0.107 ms." %} Both blocks allocate their tensor memory together with `tcgen05.alloc.cta_group::2`, and the two blocks wait for each other with a cluster barrier, `barrier.cluster`, at the start and at the end. Without the barrier at the start, a block could signal an mbarrier in the other block before that block has set it up, and without the one at the end, a block could exit while the other block still signals it.

Here is the inline PTX of the new instructions:

{% raw %}
```cpp
// The address in the cluster of the same variable in block 0
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(addr_in_block0) : "r"(shared_address));

// TMA: copy one tile into this block's shared memory, and count its bytes on an mbarrier in block 0
asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes"
             " [%0], [%1, {%2, %3}], [%4];"
             :: "r"(shared_address), "l"(&tensor_map), "r"(x), "r"(y), "r"(mbarrier_in_block0));

// 256 x 256 x 16 on the tensor cores of both SMs. The descriptors point into block 0's shared memory,
// and the tensor cores read the same addresses in block 1. p says whether to add to D, as in kernel 17
asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;\n"
             "  tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
             :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));

// When the products issued so far are done, arrive on the mbarrier at this address in blocks 0 and 1
asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
             :: "r"(mbarrier), "h"((uint16_t)0b11));
```
{% endraw %}

The three loops keep the shape of kernel 18:

```cpp
// Block r of the cluster, r = 0 or 1. Cluster c computes the 256 x 256 tiles c, c + 74, c + 148, ... of C
if (warp == 4 && lane == 0) {
    for (each tile of C of this cluster)
        for (int kt = 0; kt < K / 64; kt++) {
            // ... wait on empty[s] of this block until the tensor cores are done with buffer s ...
            mbarrier_arrive_expect_tx(full[s] of block 0, 32 KB);
            // ... TMA: copy this block's 128 rows of A and 128 columns of B into buffer s,
            //     counted on full[s] of block 0 ...
        }
} else if (warp == 5 && lane == 0 && r == 0) {
    for (each tile t of C of this cluster) {
        int a = t % 2;
        mbarrier_wait(tmem_empty[a], ...);   // both blocks have read tile t - 2 out of set a
        for (int kt = 0; kt < K / 64; kt++) {
            mbarrier_wait(full[s], ...);     // the tiles of step kt have landed in both blocks
            // ... 4 tcgen05.mma.cta_group::2 on buffer s ...
            tcgen05_commit_both(empty[s]);
        }
        tcgen05_commit_both(tmem_full[a]);
    }
} else {
    // Warps 0 to 3 of both blocks: as in kernel 19, but they arrive on tmem_empty[a] of block 0
}
```

<details markdown="1">
<summary>The pair of blocks in detail</summary>

The kernel is declared with `__cluster_dims__(2, 1, 1)`, so the GPU launches its blocks in pairs. Both blocks of a pair run at the same time, on two SMs of the same [GPC]({{ '/notes/gpu.html#clusters' | relative_url }}). Block `blockIdx.x` belongs to cluster `blockIdx.x / 2`, and the register `%cluster_ctarank` gives its place in the cluster, 0 or 1.

An address in `.shared::cta` points into the block's own shared memory, and an address in `.shared::cluster` can point into the shared memory of either block. `mapa` turns the address of a variable in this block into the address of the same variable in block 0, which is the only block that the kernel needs to reach. Both blocks run the same code, so every buffer and every mbarrier sits at the same offset in both.

For one step along `k`, the two blocks hold these parts of the 256 by 256 tile:

| | Block 0 | Block 1 |
|---|---|---|
| Rows of `A` in shared memory | 0 to 127 | 128 to 255 |
| Columns of `B` in shared memory | 0 to 127 | 128 to 255 |
| Sums in tensor memory | rows 0 to 127, all 256 columns | rows 128 to 255, all 256 columns |

The instruction descriptor says M = 256 and N = 256. The thread in block 0 passes descriptors with addresses in its own shared memory, and the tensor cores read the same addresses in block 1 for the other half of `A` and of `B`. Each SM computes its own 128 rows of sums, and for them it needs all 256 columns of `B`. Each SM therefore also reads the half of `B` that sits in the other SM. The PTX manual says where the sums go, rows 0 to 127 to block 0 and rows 128 to 255 to block 1, but it doesn't spell out how `A` and `B` are split. Kernel 20 gives correct results with the split in the table.

The mbarriers count these arrivals:

- `full[s]` in block 0 expects 2 arrivals. The copy warp of each block calls `arrive.expect_tx` on it with 32 KB, and TMA counts the 64 KB of both blocks down on it. Only block 0 issues products, so the `full[s]` of block 1 stays unused.
- `empty[s]` and `tmem_full[a]` in each block expect 1 arrival, which comes from `tcgen05.commit` with `.multicast::cluster` and the mask `0b11`, where bit `r` stands for block `r`. The copy warp of each block then waits on its own `empty[s]`.
- `tmem_empty[a]` in block 0 expects 8 arrivals, one from each of warps 0 to 3 in both blocks. The warps of block 1 arrive through the address that `mapa` gives.

</details>

Kernel 20 took 0.105 ms, which is 1,303 TFLOPS and about 5% faster than kernel 19 in the same session. At M = N = K = 8192, it is 10% faster.

### What changed

- The SMs read 1.07 GB from L2 in all instead of 1.61 GB, the same as cuBLAS.
- The tensor cores are busy 83% of the time instead of 81%.
- Each SM of kernel 20 copies half of the tile of `B`, as the run of kernel 19 that copied only half of `B` did. The run was about 15% faster than kernel 19, while kernel 20 gains only 5%. I haven't found the reason for the difference.
- Kernel 20 reaches 93% of cuBLAS. A tile takes cuBLAS about 35 thousand cycles on its busiest SM, against 39 thousand in kernel 20.

## Kernel 21: splitting the last round

Kernel 20 has 256 tiles of `C` for 74 clusters, which is 3 rounds of 74 tiles and 34 tiles left over. In the fourth round, 34 clusters compute a tile while the other 40 sit idle, and the GEMM ends only when those 34 tiles are done. cuBLAS runs the same 256 by 256 tiles and has the same idle round.

Kernel 21 cuts each of the 34 tiles of the last round into two pieces along `k`, which run on two clusters:

- Piece 0 does the first 24 of the 64 steps along `k` and stores its sums to `C`, as a whole tile would.
- Piece 1 does the other 40 steps and adds its sums to what piece 0 stored.

The busiest cluster then does 3 tiles and 40/64 of a tile instead of 4 tiles. Each piece is still a 256 by 256 tile, so a step copies the same bytes and runs the same products as in a whole tile.

[![The last round of tiles of C on the 74 clusters. In kernel 20, 34 clusters compute a fourth tile while 40 clusters sit idle, and the GEMM ends when the fourth tiles are done. In kernel 21, the 34 tiles of the last round are cut into 2 pieces along k. 34 clusters do piece 0, 6/16 of the steps, and store their sums to C. 34 clusters do piece 1, 10/16 of the steps, and add their sums to C with reduce-add. 6 clusters sit idle. The GEMM ends when the pieces of 10/16 are done]({{ '/assets/images/tc-split.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-split.svg' | relative_url }})

Piece 1 adds its sums with TMA's reduce-add. It is the TMA store of kernel 19 with `.add`, and L2 adds each number of the tile to the number that `C` holds there, so piece 1 never reads `C` itself. Piece 1 must add only after piece 0 has stored, since a store that came later would overwrite the sum. Each warp of piece 0 therefore raises a flag in global memory once its stores have reached memory, and the same warp of piece 1 waits for that flag before its first reduce-add.{% include components/sidenote.html id="sn-split" label="9" text="My first version split the steps evenly, and piece 0 left its sums in a separate buffer in global memory. Piece 1 read them back 32 columns at a time and added them in registers. Each read had to come back from L2 before the next one started, so the clusters with piece 1 finished about 10 microseconds after the others, and the split gained only 3%. With reduce-add, piece 1 reads nothing." %} Piece 0 has fewer steps than piece 1, so its stores are usually done by the time piece 1 needs them, and the wait is short. With an even split, piece 1 waited longer, and the GEMM was about 2% slower.

Here is the inline PTX of the reduce-add, and the end of the write-out of a piece:

{% raw %}
```cpp
// TMA: add a tile from shared memory to column x, row y of C. L2 does the additions
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%1, %2}], [%3];"
             :: "l"(&tensor_map), "r"(x), "r"(y), "r"(shared_address));
asm volatile("cp.async.bulk.commit_group;");
```
{% endraw %}

```cpp
// Warps 0 to 3, for tile j of the last round. Piece 0 runs on cluster 2j, piece 1 on cluster 2j + 1
if (piece == 1)
    while (load_acquire(flag[j][block][warp]) == 0) {}   // piece 0 has stored these rows
for (int c0 = 0; c0 < 256; c0 += 32) {
    // ... tcgen05.ld and the swizzled stores to buf, as in kernel 19 ...
    if (piece == 1) tma_reduce_add_2d(map_C, block_col + c0, block_row + 32 * warp, buf);
    else            tma_store_2d(map_C, block_col + c0, block_row + 32 * warp, buf);
}
if (piece == 0) {
    tma_store_wait_done();                    // cp.async.bulk.wait_group 0: the stores are in global memory
    store_release(flag[j][block][warp], 1);   // st.release.gpu: piece 1 may add now
}
```

<details markdown="1">
<summary>The order of the stores and the flag</summary>

Each warp has its own flag. Warp `w` of block `r` writes rows `32w` to `32w + 31` of the block's 128 rows, and the same warp of the other piece adds to the same rows. The two warps therefore only need to wait for each other. A split tile has 8 flags, for 4 warps in each of 2 blocks.

Lane 0 of each warp of piece 0 raises its flag in three steps after its last store:

1. `cp.async.bulk.wait_group 0` waits until all the TMA stores of the thread have written their sums to global memory. The `.read` version of kernel 19 would wait only until TMA had read the buffer.
2. `fence.proxy.async` orders the writes of TMA, which go on TMA's own path, before the thread's next ordinary memory access.
3. `st.release.gpu` sets the flag to 1. A store with `.release` makes every write that the thread ordered before it visible to any thread that reads the new value with an `.acquire` load. The `.gpu` part covers threads anywhere on the GPU, because the two pieces run on clusters that can be anywhere on the chip.

Lane 0 of the same warp of piece 1 takes three steps before its first reduce-add:

1. `ld.acquire.gpu` reads the flag until it is 1. The thread then sees every write that piece 0 ordered before it set the flag.
2. The lane sets the flag back to 0 for the next launch, since no other thread reads it again in this launch.
3. `fence.proxy.async` orders the load of the flag before the TMA reduce-adds that follow, which go on TMA's own path.

</details>

Kernel 21 took 0.098 ms, which is 1,401 TFLOPS and about 7% faster than kernel 20. Over five runs in the same session, kernel 21 averaged 0.0981 ms and cuBLAS averaged 0.0985 ms, which is 1,395 TFLOPS, so kernel 21 was 0.4% faster than cuBLAS.

### What changed

- The idle round is gone, but the gain is smaller than the 9% of work that the busiest cluster no longer does.
- The gain is smaller because of power. The B200's power limit is 1,000 W, and the GEMMs here draw about 985 W. The GPU keeps lowering its clock to stay under the limit. When 40 clusters sit idle in the last round, the GPU draws less and the clock rises. The busy clusters then finish sooner, so the idle round cost less than it seemed.{% include components/sidenote.html id="sn-power" label="10" text="To see this, I read the GPU's energy counter with NVIDIA's NVML library before and after 40,000 GEMMs in a row. Every kernel drew about 980 to 990 W, and kernel 21 and cuBLAS used about the same energy, 99 to 101 mJ for each GEMM. At the power limit, the time of a GEMM is its energy divided by the power, so a kernel gets faster only by using less energy." %}
- Power also explains the cost of the stores that kernel 19 couldn't find. In a version of kernel 21 that fills the buffers but sends no TMA stores, a step takes almost the same number of cycles, but the clock is about 7% higher. The TMA stores use energy, so the GPU runs at a lower clock. The number of cycles in the loop barely changes.
- For the same reason, a shorter loop in the product warp didn't change the time. With a running buffer index and descriptors that it only adds offsets to, the warp gets through a step in 493 cycles instead of 568, but the tensor cores then draw more power and the clock drops.
- At M = N = K = 8192, `A` and `B` don't fit in L2 together, and in row order every round of 74 tiles reads all of `B` from memory again. Kernel 21 therefore takes the tiles in bands of 8 rows of tiles, column by column, when `A` and `B` don't fit in L2. The bands make kernel 21 8% faster at 8192, but cuBLAS is still 2 to 8% faster there, depending on the session.

## Kernel 22: a shorter start and end

A GEMM of kernel 21 takes about 97 microseconds, and the tensor cores of the busiest cluster compute products for about 84 of them. The other 13 microseconds or so pass before the first product, after the last product, and in the pause between two GEMMs, when the GPU finishes one launch and starts the next. Kernel 22 runs the same products as kernel 21 and shortens the time around them.

[![One GEMM on the busiest cluster in kernel 21 and in kernel 22, as a start, the products, an end and a pause before the next GEMM. In kernel 21, the start takes 3.2 microseconds, with a cluster barrier, the allocation of tensor memory, a second cluster barrier and then the first copies. The products are 232 steps along k. The end takes 7.8 microseconds, with the write-out of the last tile and a third cluster barrier. In kernel 22, the start takes 2.1 microseconds, with one cluster barrier and then the first copies, and the allocation runs at the same time. The products are 224 steps. The end takes 4.8 microseconds, and each TMA store of the last write-out has its own buffer. The pause is 2.1 microseconds in both]({{ '/assets/images/tc-launch.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-launch.svg' | relative_url }})

The start is shorter because the blocks wait for each other once instead of twice, and because each thread finds its first tile faster:

- Kernel 21 passed a cluster barrier before it allocated the tensor memory, and a second one after it. The first barrier makes sure that both blocks have set up their mbarriers before either block signals the other. The second hands the address of the allocated columns to every warp of both blocks.
- Kernel 22 allocates all 512 columns of tensor memory, so the sums always start at column 0. No warp then needs to read the address. The product warp of each block allocates the tensor memory itself. The thread that issues the products is one of its lanes, so it can't start before the allocation is done.{% include components/sidenote.html id="sn-alloc" label="11" text="tcgen05.alloc.cta_group::2 is more than one instruction. The compiler turns it into an exchange between the two blocks. Block 0 finds free columns for both SMs, writes their address into block 1's shared memory, and arrives on a hidden mbarrier there, and block 1 waits on that mbarrier. I first put the allocation before the wait of the cluster barrier, and NVIDIA's checking tool, compute-sanitizer, reported that block 0 can read the hidden mbarrier while block 1's start-up code still sets it up. After the wait, both blocks have started, and the report is clean." %}
- The copies go into shared memory and don't need the tensor memory. The copy warp therefore issues its first copies right after the barrier, while the product warp allocates.
- `get_work`, the function that gives a thread its next tile, divided by the number of clusters and by the number of tiles in a row of `C`. The GPU has no instruction for integer division, so a division by a number that is unknown when the kernel is compiled becomes a sequence of instructions. In kernel 21, the divisions took about 100 instructions on each call. The program on the CPU now divides once for each GEMM and passes the results to the kernel.

The end is shorter because the last tile of a cluster is written out faster, and because a block no longer waits for the other block before it exits:

- In a write-out, each warp sends its 32 rows of sums to `C` in 8 TMA stores of 32 by 32 sums, 4 KB each. The warp has one buffer for them, and it waits until TMA has read one store out of the buffer before it writes the sums of the next store into it. During the GEMM, a write-out runs while the tensor cores compute the next tile, so the waits cost nothing. The last write-out of a cluster runs after the last product, so it adds its whole time to the GEMM.
- After the last product of a cluster, the buffers of `A` and `B` are free. In the last write-out, each TMA store gets its own 4 KB there, and the warp doesn't wait.
- Kernel 21 ended with a third cluster barrier, so that no block exits while the other block still signals its mbarriers. In kernel 22, warps 0 to 3 arrive on `tmem_empty[a]` only if a later tile uses set `a` again. A block then never signals the other block after the last product, and each block frees its tensor memory and exits when its own warps are done.

The pieces of the split tiles also move. The code calls each tile or piece that a cluster computes an item of the cluster. In kernel 21 the pieces ran last on their clusters, and piece 0 had fewer steps than piece 1 so that its stores were done in time. In kernel 22, piece 0 is the first item of its cluster, and piece 1 is the second item of its cluster, after one whole tile. Piece 0 has stored its sums long before piece 1 adds to them, so both pieces can have 32 steps, and the busiest cluster does 224 steps instead of 232.

[![The order of the tiles and the pieces on a cluster. In kernel 21, 34 clusters compute 3 tiles and then piece 0, 6/16 of the steps, and 34 clusters compute 3 tiles and then piece 1, 10/16 of the steps. In kernel 22, 34 clusters compute piece 0 first, 8/16 of the steps, and then 3 tiles. 34 clusters compute one tile, then piece 1, 8/16 of the steps, then 2 tiles. 6 clusters compute 3 tiles. The GEMM ends after 3 tiles and 8/16 of a tile instead of 3 tiles and 10/16]({{ '/assets/images/tc-pieces.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/tc-pieces.svg' | relative_url }})

The stores to `C` also carry a policy for L2. At M = N = K = 4096, `A`, `B` and `C` take 134 MB together and L2 holds 126 MB, so L2 has to drop numbers all the time. The kernel copies each number of `A` and `B` into the SMs 16 times, but it writes each number of `C` once and never reads it. With the policy `L2::evict_first` on the TMA stores, L2 drops the numbers of `C` first.

Here is the inline PTX of the new instructions:

{% raw %}
```cpp
// The cluster barrier. fence.mbarrier_init has already made the mbarriers visible to the other block,
// so the arrival doesn't have to do it again
asm volatile("barrier.cluster.arrive.relaxed.aligned;");
asm volatile("barrier.cluster.wait.acquire.aligned;");

// A policy for L2: drop these numbers first
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));

// The TMA store of kernel 19 with the policy
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;"
             :: "l"(&tensor_map), "r"(x), "r"(y), "r"(shared_address), "l"(policy));
```
{% endraw %}

The start, the write-out and the end of a block are now:

```cpp
// Start, in every thread of both blocks
// ... thread 0 sets up the mbarriers ...
cluster_barrier();                     // the only one
if (warp == 5) tcgen05_alloc(512);     // in both blocks, while warp 4 issues the first copies
uint32_t tmem_d = 0;                   // all 512 columns, so the sums start at column 0

// Warps 0 to 3, for item t of the n items of this cluster
bool last = (t + 1 == n), reused = (t + 2 < n);
for (int c0 = 0; c0 < 256; c0 += 32) {
    // ... tcgen05.ld ...
    if (c0 == 224 && reused) mbarrier_arrive(tmem_empty[a] of block 0);
    if (last) buf = buffers_of_A_and_B + 4096 * (8 * warp + c0 / 32);   // a buffer for each TMA store
    else      tma_store_wait();                                          // the one buffer is free again
    // ... the swizzled stores to buf, then the TMA store with the policy ...
}

// End
__syncthreads();                       // the warps of this block are done
if (warp == 0) tcgen05_dealloc(512);
```

<details markdown="1">
<summary>Division without a divide instruction, the relaxed barrier and the L2 policy</summary>

The GPU has no instruction for integer division. In the machine code of kernel 21, a division by a number that is known only at run time takes about 20 instructions:

1. `I2F.RP` turns the divisor into a float, and `MUFU.RCP` takes its reciprocal.
2. `F2I` turns the reciprocal back into an integer, and multiplications with `IMAD.HI` refine it and give a first quotient.
3. Two steps of compare and subtract correct the last error of the quotient.

Kernel 22 only divides numbers below 2²⁰. For the tiles in row order, the program on the CPU passes `1 / d` as a float. The kernel computes `x / d` as `(int)((x + 0.5f) * inv_d)`, which is an addition, a multiplication and two conversions. The result is exact. With `x = q d + r` and `0 <= r < d`, the number `(x + 0.5) / d` lies at least `0.5 / d` above `q` and at least `0.5 / d` below `q + 1`. Rounding `1 / d` and the product to floats changes the value by at most about `x / d × 2⁻²³`. When `x` is below 2²⁰, the change is less than `1 / (8d)`, so the conversion still rounds down to `q`.

By default, `barrier.cluster.arrive` makes the earlier writes of a thread visible to the threads that pass `barrier.cluster.wait`. With `.relaxed`, the arrival does nothing for the writes. The only writes that the other block needs before the barrier are the setups of the mbarriers. `fence.mbarrier_init.release.cluster` has already made them visible, so the threads that pass the wait still see them.

`createpolicy.fractional.L2::evict_first.b64 policy, 1.0` makes a 64-bit policy for L2. The fraction is the share of the stored numbers that get the priority `evict_first`, and 1.0 gives it to all of them. The other priorities are `evict_normal`, `evict_last` and `evict_unchanged`. With `.L2::cache_hint`, the TMA store passes the policy along with its sums.

</details>

Kernel 22 took 0.094 ms, which is 1,460 TFLOPS. Over five runs in the same session, kernel 22 averaged 0.0924 ms, kernel 21 averaged 0.0961 ms and cuBLAS averaged 0.0958 ms, so kernel 22 was 3.9% faster than kernel 21 and 3.5% faster than cuBLAS.

### What changed

- The time outside the products fell from about 13 to about 9 microseconds, and the busiest cluster does 8 steps fewer. The GEMM is only 3 to 4% faster, because of the power limit again. The tensor cores now work for a larger share of the time, so the GPU draws more power and lowers its clock.
- The numbers in `A` and `B` decide how much power the GPU draws. With random numbers, the GPU reaches its power limit and lowers its clock by about a quarter. With `A` and `B` all zero, the GPU draws about 920 W and keeps its full clock. Kernel 22 then reaches 1,935 TFLOPS, which is 86% of the listed 2,250 TFLOPS, and it is 8% faster than kernel 21 instead of 3 to 4%. cuBLAS reaches 1,765 TFLOPS with the same zeros. So the power limit is most of the distance to the listed speed.{% include components/sidenote.html id="sn-zero" label="12" text="I measured the power and not its cause. A likely cause is that a circuit draws most of its power when its bits change, and with zeros the bits in the multipliers stay the same. At the full clock, the busiest cluster's products with their copies take about 65 of the 71 microseconds of a GEMM, which would be about 2,100 TFLOPS without the start, the end and the pause. The rest of the distance to 2,250 is in the steps themselves, because a step with its copies takes about 6% longer than the listed speed allows." %}
- When a tile has few steps along `k`, its products can finish before the write-out of the tile before it, and then the write-out sets the pace. For tiles of 16 steps or fewer, each of warps 0 to 3 therefore has a second buffer, and it fills one buffer while TMA reads the other. At K = 1024, kernel 22 is 18% faster than kernel 21.
- At M = N = K = 8192, kernel 22 takes the same 0.76 ms as kernel 21. A GEMM is 8 times as long there, so the 4 microseconds are too few to measure.

## Results

All times are for M = N = K = 4096 with BF16 inputs and FP32 sums on the B200.

| Kernel | Time (ms) | TFLOPS | % of cuBLAS |
|---|---|---|---|
| cuBLAS | 0.0985 | 1,395 | 100% |
| 12, one warp for each 16 × 8 tile | 10.29 | 13.36 | 1.0% |
| 13, shared memory, warp tiles and ldmatrix | 1.30 | 105.4 | 7.6% |
| 14, swizzled tiles | 0.75 | 183.0 | 13.1% |
| 15, a pipeline of copies with cp.async | 0.45 | 303.0 | 21.7% |
| 16, TMA and mbarrier | 0.31 | 449.3 | 32.2% |
| 17, tcgen05 and tensor memory | 0.16 | 863.2 | 61.9% |
| 18, a persistent kernel with warp roles | 0.121 | 1,134 | 81.3% |
| 19, writing C with TMA, and two sets of sums | 0.109 | 1,260 | 90.3% |
| 20, two SMs share a tile | 0.105 | 1,303 | 93.4% |
| 21, splitting the last round | 0.098 | 1,401 | 100.4% |
| 22, a shorter start and end | 0.095 | 1,446 | 103.7% |

B200s differ by a few percent from one session to the next. Kernel 22 ran on a faster one than the cuBLAS run of the table, so its row is its time against cuBLAS in its own session, scaled to the table's cuBLAS time.

## Other sizes

Kernel 22 is tuned for M = N = K = 4096. I chose the tile of 256 by 256, the 6 buffers and the split of the last round at 4096. I stopped at kernel 22 because every part that is left is small:

- The busiest cluster does 224 steps, and an equal share for all 74 clusters would be 221.
- About 9 of the 94 microseconds of a GEMM pass outside the products. An empty kernel already takes about 1.7 microseconds for each launch, and the first copies need about 1 microsecond to arrive.
- The largest part of the distance to 2,250 TFLOPS is the power limit, and a kernel can't change it.

At other sizes, the same choices can be wrong. I timed kernel 22 against cuBLAS at about 30 sizes, each pair in the same session:

- At M = N = 4096 with K of 3072 or more, kernel 22 is 3 to 6% faster. At K = 1536 and K = 2048, the two are level.
- At M = N = 4096 with K from 128 to 1024, cuBLAS is 5 to 15% faster. A tile then has few steps, so the write-outs set the pace. At K of 768 or less, the split of the last round also costs more than it saves, because piece 1 waits for the stores of piece 0.
- The split needs the tiles of the last round to number at most half the clusters, so that each tile gets two clusters. At M = N = K = 3072, 70 tiles are left for the 74 clusters, and at M = N = K = 8192, 62 are left. No tile is split at either size, and cuBLAS is 2 to 4% faster, depending on the session. The split also gains less when each cluster computes many tiles, because half a tile is then a small share of the GEMM.
- A `C` of 1024 by 1024 has only 16 tiles, so only 16 of the 74 clusters get work. Kernel 22 then runs at about half the speed of cuBLAS.

Kernel 22 is therefore fast where each cluster computes a few long tiles and the last round can be split. At other sizes it can be slower than cuBLAS, and its tile, its 6 buffers and its split would need tuning again. Its `K` and `N` must also be multiples of 8, and cuBLAS takes any size.

A kernel for every size would pick its tile, the order of its tiles and its split from M, N and K. cuBLAS runs a different kernel at M = N = 1024 with K = 4096 from the one it runs at M = N = K = 4096.

## References

1. [NVIDIA, Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), the reference for `mma`, `ldmatrix`, `cp.async`, TMA, `mbarrier` and `tcgen05`
2. [Aleksa Gordić, Inside NVIDIA GPUs: Anatomy of high performance matmul kernels](https://www.aleksagordic.com/blog/matmul)
3. [gau-nernst, tcgen05 for dummies](https://gau-nernst.github.io/tcgen05)
4. [Modular, Matrix Multiplication on NVIDIA's Blackwell, Part 3: The Optimizations Behind 85% of SOTA Performance](https://modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-3-the-optimizations-behind-85-of-sota-performance)
5. [Modular, Matrix Multiplication on Blackwell, Part 4: Breaking SOTA](https://modular.com/blog/matrix-multiplication-on-blackwell-part-4---breaking-sota)
6. [Lei Mao, CUDA Shared Memory Swizzling](https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/)
