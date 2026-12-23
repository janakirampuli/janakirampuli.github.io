---
layout: notes
title: "FlashAttention series"
description: "How FlashAttention computes exact attention without writing the score matrix to GPU memory, and what versions 2, 3 and 4 changed to run faster on the A100, the H100 and the B200."
date: 2026-12-23
tags: ["gpu", "cuda", "attention", "llm"]
project: gpu-programming
part: 4
published: true
hero: flash-attention
extra_css:
  - /assets/css/transformer.css
  - /assets/css/gpu.css
---

## Contents

<div class="ia-toc" markdown="1">

- [Why attention is slow](#why-attention-is-slow)
- [Keeping the scores on the chip](#keeping-the-scores-on-the-chip)
- [Softmax in pieces](#softmax-in-pieces)
- [FlashAttention](#flashattention)
- [The backward pass](#the-backward-pass)
- [FlashAttention-2](#flashattention-2)
- [FlashAttention-3](#flashattention-3)
- [FlashAttention-4](#flashattention-4)
- [Results](#results)
- [References](#references)

</div>

## Why attention is slow

For one head, [attention]({{ '/notes/transformer.html#attention' | relative_url }}) takes three steps. The sequence length $N$ is the number of tokens, and the head dimension $d$ is the length of each query, key and value vector.

```python
S = Q @ K.T / math.sqrt(d)    # scores,  N x N
P = torch.softmax(S, dim=-1)  # weights, each row adds up to 1
O = P @ V                     # output,  N x d
```

$Q$, $K$, $V$ and $O$ have $N \times d$ numbers each, and $S$ and $P$ have $N \times N$. $S$ and $P$ grow with the square of the sequence length, so for a long sequence they are far larger than the rest.

Let's call the code above standard attention. It runs each step as at least one kernel of its own, and a kernel has to leave its result in HBM for the next one. The GPU therefore writes $S$, reads it, writes $P$ and reads it again.

[![Standard attention as three kernels, with N = 8192 and d = 128 drawn to scale. Q, K, V and O are thin strips of 2 MB each in HBM, and S and P are squares of 134 MB each. Kernel 1 reads Q and K and writes S. Kernel 2 reads S and writes P. Kernel 3 reads P and V and writes O]({{ '/assets/images/fa-standard.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa-standard.svg' | relative_url }})

A kernel is limited either by its math or by the data it moves. The number of operations it does for each byte it moves is its [arithmetic intensity]({{ '/notes/cuda-matmul.html#b200' | relative_url }}). Each GPU has a ridge point, where the math and the copies take equally long, and a kernel below it waits on HBM.

The math and the copies can both be counted for each score. The first product takes $d$ multiplications and $d$ additions to compute a score, and the second takes as many to use its weight, so the products do $4d$ operations for each score. The kernels write the score, read it, write its weight and read it again, so they move 4 numbers for each score, and next to them everything else is small. Standard attention therefore does about $d$ operations for each number that it moves, or $d/2$ for each byte in BF16. With $d = 128$, the intensity is 64, and the ridge point of the A100 is above 150.{% include components/sidenote.html id="sn-ridge" label="1" text="The tensor cores of the A100 do 312 trillion operations per second, and its HBM moves 1.5 to 2 trillion bytes per second, depending on the model. The ratio is 156 to 208 operations per byte." %}

A longer sequence doesn't help. When two square matrices are multiplied, the math grows faster than the data, so a large enough product is always above the ridge point. In attention, both the math and the data grow with the number of scores, so the intensity stays at $d/2$ for every length. The softmax kernel is the worst of the three, because it reads and writes a number for every few operations.

## Keeping the scores on the chip

The rest of the forward pass only uses $O$, which is small, and never looks at $S$ or $P$. One kernel could therefore compute a few rows of $S$, turn them into the same rows of $O$, and then overwrite them with the next rows, so that the scores never go to HBM.

The softmax makes it harder, because it divides each score by a sum over the whole row, so it seems to need every score of the row before it can start. The shared memory of an SM has room for only a few whole rows of a long sequence, and the kernel would have to read all of $K$ and $V$ again for every few rows.

[![The score matrix cut into tiles, with one row of tiles and one tile marked. One row of tiles takes 2 MB, the shared memory of one SM of the H100 is 228 KB, and one tile takes 32 KB]({{ '/assets/images/fa-tiles.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa-tiles.svg' | relative_url }})

A tile of 128 by 128 scores fits easily, so the kernel could work on one tile at a time, if the softmax could too.

## Softmax in pieces

Take one row of $S$ with the scores $s_i$, and let $v_i$ be the rows of $V$. The output of the row is one sum divided by another:

$$
\frac{\sum_i e^{s_i} \, v_i}{\sum_i e^{s_i}}
$$

A kernel can build both sums one tile at a time. It adds the terms of each tile to two running sums and divides once, after the last tile, so it never needs the whole row at once.

The problem is that $e^s$ can be too large for FP32. A softmax therefore first subtracts the largest score $m$ of the row from every score. The result stays the same, because the subtraction divides both sums by the same number $e^m$, and no exponential is larger than 1. A kernel that works in tiles only knows $m$ after the last tile, though, and it needs $m$ from the first one.

The kernel can use the largest score so far instead, and correct the sums when a later tile has a larger one. Suppose that a row has the scores 1 and 3 in its first tile, and 5 and 2 in its second. After the first tile, the maximum is 3 and the sum of the exponentials is

$$
\ell = e^{1-3} + e^{3-3}
$$

The second tile raises the maximum to 5, so the sum over both tiles should be

$$
\underbrace{e^{1-5} + e^{3-5}}_{\text{first tile}} + \underbrace{e^{5-5} + e^{2-5}}_{\text{second tile}}
$$

The part of the first tile is the old sum times $e^{3-5}$, because both of its exponents went down by 2. The kernel can correct the old sum with one multiplication, and it doesn't need the scores 1 and 3 again. The same factor corrects the sum for the output, which has the same exponentials in it.

In general, when the maximum grows from $m$ to $m'$, every old exponential changes by the same factor:

$$
e^{s - m'} = e^{s - m} \cdot e^{m - m'}
$$

Here is the loop for one row:

```python
def attend_row(s, v, tile):        # scores and values of one row
    m, l, o = -math.inf, 0.0, 0.0  # maximum, sum, output
    for j in range(0, len(s), tile):
        s_j, v_j = s[j:j+tile], v[j:j+tile]
        m_new = max(m, s_j.max().item())
        fix = math.exp(m - m_new)  # 1 if the maximum didn't change
        p = torch.exp(s_j - m_new)
        l = l * fix + p.sum()
        o = o * fix + p @ v_j
        m = m_new
    return o / l
```

Only `m`, `l` and `o` carry over from one tile to the next. After every tile, they are the maximum and the two sums for the part of the row that the kernel has seen so far:

$$
m = \max_i s_i, \qquad \ell = \sum_i e^{s_i - m}, \qquad o = \sum_i e^{s_i - m} \, v_i
$$

After the last tile, they cover the whole row, so $o / \ell$ is the output of the full softmax.

The maximum cancels in $o / \ell$, so any other $m$ would give the same output, as long as both sums use the same one. The exact maximum is only a safe choice that keeps the exponentials small, and FlashAttention-4 uses that freedom later.

The method is called online softmax, and it comes from [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (Milakov and Gimelshein, 2018). The result is exact, up to rounding, so a model gets the same attention as before.

## FlashAttention

[FlashAttention](https://arxiv.org/abs/2205.14135) (Dao and others, 2022) puts the three steps into one kernel and runs the online softmax on many rows at once. Each tile takes 128 rows of $Q$ and 128 rows of $K$ and $V$, and `m` and `l` now have one number for each row of $Q$. Here are the loops of the first paper:

```python
def flash_attention(Q, K, V, tile=128):
    N, d = Q.shape
    O = torch.zeros(N, d)                                 # HBM
    m = torch.full((N, 1), -math.inf)                     # HBM
    l = torch.zeros(N, 1)                                 # HBM
    for j in range(0, N, tile):
        K_j, V_j = K[j:j+tile], V[j:j+tile]               # to shared memory
        for i in range(0, N, tile):
            r = slice(i, i + tile)
            S = Q[r] @ K_j.T / math.sqrt(d)               # tensor cores
            m_new = torch.maximum(m[r], S.amax(1, keepdim=True))
            fix = torch.exp(m[r] - m_new)
            P = torch.exp(S - m_new)                      # registers
            l_new = l[r] * fix + P.sum(1, keepdim=True)
            O[r] = (O[r] * l[r] * fix + P @ V_j) / l_new  # HBM
            m[r], l[r] = m_new, l_new                     # HBM
    return O, m, l
```

`S` and `P` are now 128 by 128, and each tile overwrites the one before it. Besides the inputs and the output, the kernel keeps only `m` and `l` in HBM, which is two numbers for each row, so its extra memory grows with $N$ instead of $N^2$. It returns both, because the backward pass needs them.

The outer loop goes over $K$ and $V$, so the kernel computes a part of every row of `O` before it moves on to the next 128 tokens of $K$. In between, `O`, `m` and `l` wait in HBM. The kernel also divides `O` by the sum after every tile, so the next update first multiplies it by the old sum `l[r]` to undo the division.

[![The path of one tile. 128 rows of Q, K and V go from HBM to shared memory. A tensor core computes S from Q and K. The FP32 cores and the special function unit update the maximum and the sum and compute P. A tensor core adds P times V to 128 rows of O. O, the maximum and the sum are read from HBM for every tile and written back after it. S and P never leave the SM]({{ '/assets/images/fa-tile-path.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa-tile-path.svg' | relative_url }})

For the forward and backward pass of attention in GPT-2 medium on an A100, with $N = 1024$ and $d = 64$, the paper measured:

| | Standard attention | FlashAttention |
|---|---|---|
| Operations | 66.6 billion | 75.2 billion |
| HBM traffic | 40.3 GB | 4.4 GB |
| Time | 41.7 ms | 7.3 ms |

FlashAttention does more math, because its backward pass computes $S$ and $P$ a second time. It's still about 6 times faster, because it moves far less data to and from HBM.

### How much HBM traffic is left

$S$ and $P$ no longer move, but the kernel now moves $Q$ and $O$ for every tile. For one row of a tile, it reads $d$ numbers of $Q$, reads $d$ numbers of $O$ and writes them back, which makes $3d$ numbers. If the tile has $B$ tokens of $K$, the row has $B$ scores, so the kernel moves

$$
\frac{3d}{B}
$$

numbers for each score, and standard attention moves 4. $K$ and $V$ are read only once, so they hardly count, and `m` and `l` are small.

The kernel therefore saves traffic when a tile has many more tokens of $K$ than $d$. With $d = 64$ and $B = 256$, it moves less than one number for each score. With $d = 128$ and $B = 128$, it moves 3, which is only a quarter less than standard attention.

The memory of the SM limits $B$, because the tiles of $Q$, $K$, $V$ and $O$ have to fit there at the same time. If the SM can hold $M$ numbers and each tile gets a quarter of them, $B$ is $M/4d$, and the kernel moves $12d^2/M$ numbers for each score. The paper also proves that no exact attention algorithm can do better than a constant times $d^2/M$ for every size of $M$.

In the paper's test with $d = 64$, larger tiles made the kernel faster up to 256 tokens. After that, other limits such as the math decide the speed, so less traffic doesn't help.

## The backward pass

Training also needs the gradients of $Q$, $K$ and $V$. Here is the forward pass of one head again, as three formulas:

$$
\begin{aligned}
S &= QK^\top / \sqrt{d} \\
P &= \mathrm{softmax}(S) \\
O &= PV
\end{aligned}
$$

The backward pass starts from the gradient of the output, $dO$, and goes back through the same three steps in reverse order. Here $dX$ is the gradient of the loss with respect to $X$, and it has the same shape as $X$:

$$
\begin{aligned}
dV &= P^\top dO && \text{from } O = PV \\
dP &= dO \, V^\top && \text{from } O = PV \\
dS &= P \odot (dP - D) && \text{from the softmax} \\
dQ &= dS \, K / \sqrt{d} && \text{from } S = QK^\top / \sqrt{d} \\
dK &= dS^\top Q / \sqrt{d} && \text{from } S = QK^\top / \sqrt{d}
\end{aligned}
$$

### Going back through a product

Four of the five lines come from one rule for matrix products. In $C = AB$, the number $A_{ik}$ is multiplied by $B_{kj}$ and added to $C_{ij}$, for every column $j$. A small change in $A_{ik}$ therefore changes each $C_{ij}$ of its row by $B_{kj}$ times as much, and the chain rule adds up the effects:

$$
dA_{ik} = \sum_j dC_{ij} \, B_{kj}, \qquad dB_{kj} = \sum_i A_{ik} \, dC_{ij}
$$

In matrix form, $dA = dC \, B^\top$ and $dB = A^\top dC$. With $O = PV$, the rule gives $dP$ and $dV$. With $S = QK^\top / \sqrt{d}$, it gives $dQ$ and $dK$, and the scale $1/\sqrt{d}$ stays in both.

### Going back through the softmax

The softmax works on each row on its own, so take one row with scores $s_j$ and weights $p_j = e^{s_j} / \sum_k e^{s_k}$. A score $s_i$ changes every weight of its row, because it is in the sum at the bottom of each one. It also changes the top of its own weight $p_i$:

$$
\frac{\partial p_j}{\partial s_i} = p_j \, (\delta_{ij} - p_i)
$$

$\delta_{ij}$ is 1 when $i = j$ and 0 otherwise. The chain rule adds up the effect of $s_i$ on every weight of the row:

$$
ds_i = \sum_j dp_j \, \frac{\partial p_j}{\partial s_i} = p_i \, dp_i - p_i \sum_j p_j \, dp_j = p_i \, (dp_i - D)
$$

$D = \sum_j p_j \, dp_j$ is one number for the whole row. For all the rows at once, with one $D$ for each row, the result is $dS = P \odot (dP - D)$, where $\odot$ multiplies two matrices element by element.

$D$ seems to need a whole row of $P$ and $dP$, which the kernel never has at the same time. The row of $dP$ comes from $dO \, V^\top$, though, so $D$ for row $i$ simplifies to the dot product of two rows that the kernel already has:

$$
D_i = \sum_j P_{ij} \, (dO_i \cdot V_j) = dO_i \cdot \sum_j P_{ij} V_j = dO_i \cdot O_i
$$

$O$ comes from the forward pass, so the kernel can compute $D$ from $dO$ and $O$ alone, without going through the tiles.

### The backward pass in tiles

The formulas use $P$, which the forward pass dropped. Saving it would bring back the $N^2$ memory and the HBM traffic, so the kernel computes each tile of $S$ and $P$ again from $Q$ and $K$.

The softmax is simpler the second time, because the forward pass has already found the final maximum and sum of each row. FlashAttention saves both, so each weight needs no correction:

$$
P = \frac{e^{S - m}}{\ell}
$$

With dropout, the forward pass also saves the state of its random number generator, so that the backward pass can draw the same mask again instead of reading it from HBM.

Here is the whole backward pass in tiles, with `m` and `l` from the function above:

```python
def flash_attention_backward(Q, K, V, O, dO, m, l, tile=128):
    N, d = Q.shape
    dQ, dK, dV = (torch.zeros(N, d) for _ in range(3))
    D = (dO * O).sum(1, keepdim=True)
    for j in range(0, N, tile):
        c = slice(j, j + tile)                # tokens of K and V
        for i in range(0, N, tile):
            r = slice(i, i + tile)            # tokens of Q
            S = Q[r] @ K[c].T / math.sqrt(d)  # product 1, again
            P = torch.exp(S - m[r]) / l[r]
            dV[c] += P.T @ dO[r]              # product 2
            dP = dO[r] @ V[c].T               # product 3
            dS = P * (dP - D[r]) / math.sqrt(d)
            dQ[r] += dS @ K[c]                # product 4
            dK[c] += dS.T @ Q[r]              # product 5
    return dQ, dK, dV
```

Each tile needs 5 products, and the forward pass needs 2. The gradients also add up in different directions. A column of tiles gives a part of $dK$ and $dV$, and a row of tiles gives a part of $dQ$.

[![Two grids of tiles. On the left, one column of tiles is marked, and it gives 128 rows of dK and dV. On the right, one row of tiles is marked, and it gives 128 rows of dQ]({{ '/assets/images/fa-backward.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa-backward.svg' | relative_url }})

When the tiles of a head are split among blocks, which starts with FlashAttention-2, one block can't compute both a whole row and a whole column. The kernel gives each block a column, so the block adds up $dK$ and $dV$ on the chip, and each tile adds its part of $dQ$ into HBM. Many blocks add to the same rows of $dQ$, so they use atomic adds, which are adds that other blocks can't interrupt.

## FlashAttention-2

The forward pass of FlashAttention reaches less than half of the A100's peak speed, and a good matrix multiplication reaches 80 to 90%. [FlashAttention-2](https://arxiv.org/abs/2307.08691) (Dao, 2023) closes most of the gap. It does less math outside the tensor cores, and it splits the work differently among the blocks and the warps.

### Less math outside the tensor cores

On the A100, the tensor cores are 16 times faster than the FP32 cores, so each operation outside the two products costs as much as 16 inside them.

The products do $4d$ operations for each score, which is 512 with $d = 128$. The softmax does only about four, because it compares the score with the maximum, subtracts the maximum, takes the exponential and adds it to the sum. Four operations next to 512 are less than 1% of the math, but at 16 times the cost they take at least an eighth as long as the products. The exponential is slower still, because it runs on a separate unit, the special function unit, which the section on FlashAttention-3 comes back to.

The output counts too. With 128 rows and $d = 128$, a tile has as many numbers of `O` as it has scores, so one more operation on each number of `O` costs as much as one more on each score. FlashAttention keeps `O` divided by the sum after every tile, so it scales both the old `O` and the part that the new tile adds. FlashAttention-2 leaves `O` undivided. The old `O` still needs the correction `fix`, but the new part is added as it is, and the kernel divides only once, after the last tile.

The backward pass also gets simpler. FlashAttention-2 saves one number for each row, $L = m + \log \ell$, instead of $m$ and $\ell$. Each weight is then a single exponential, without a division:

$$
P = \frac{e^{S - m}}{\ell} = e^{S - m - \log \ell} = e^{S - L}
$$

### Rows for each block

A GPU runs a kernel as many blocks, which are groups of threads, and each block runs on one SM. The A100 has 108 SMs, so a kernel needs at least 108 blocks to give every SM some work.

FlashAttention runs one block for each head of each text in the batch. Long texts take a lot of memory, so a batch of long texts has only a few texts, and then there are fewer blocks than SMs. For example, one text with 16 heads gives 16 blocks, so only 16 of the 108 SMs have work, and the others wait.

FlashAttention-2 splits each head into more blocks. The rows of $O$ don't depend on each other, so a block can take 128 rows of $Q$ and go through all of $K$ and $V$ on its own. For that, FlashAttention-2 swaps the two loops, so that the loop over the rows of $Q$ is on the outside, an idea that the paper credits to Phil Tillet's version of FlashAttention in Triton. One head with 8192 tokens has 8192 rows, so it gives 64 blocks of 128 rows instead of 1 block, and the text with 16 heads gives 16 times as many, 1,024 blocks, which is enough for every SM. The block also keeps its rows of `O` on the chip until they are finished, instead of reading and writing them for every tile.

The new order changes the HBM traffic as well. Each block reads its rows of $Q$ and writes its rows of $O$ only once, and for every tile it reads new rows of $K$ and $V$. One token of $K$ and $V$ is $2d$ numbers, and a block with $B$ rows of $Q$ uses it for $B$ scores, so the kernel moves $2d/B$ numbers for each score instead of $3d/B$. Much of it doesn't come from HBM, because the blocks of one head run at the same time and read the same $K$ and $V$. $K$ and $V$ of one head fit in the L2 cache, so a tile that one block has read is often still there for the others.

With the changes so far, the forward pass is:

```python
def flash_attention_2(Q, K, V, tile=128):
    N, d = Q.shape
    O, L = torch.empty(N, d), torch.empty(N, 1)   # HBM
    # each i is one block
    for i in range(0, N, tile):
        Q_i = Q[i:i+tile]
        m = torch.full((len(Q_i), 1), -math.inf)  # registers
        l = torch.zeros(len(Q_i), 1)              # registers
        o = torch.zeros(len(Q_i), d)              # registers
        for j in range(0, N, tile):
            S = Q_i @ K[j:j+tile].T / math.sqrt(d)
            m_new = torch.maximum(m, S.amax(1, keepdim=True))
            fix = torch.exp(m - m_new)
            P = torch.exp(S - m_new)
            l = l * fix + P.sum(1, keepdim=True)
            o = o * fix + P @ V[j:j+tile]         # no division
            m = m_new
        O[i:i+tile] = o / l                       # one division
        L[i:i+tile] = m + torch.log(l)
    return O, L
```

### Rows for each warp

The warps of a block share the work of each tile. FlashAttention splits $K$ and $V$ among them, so each warp has a part of the sum for all 128 rows, and the warps have to add up their parts through shared memory. FlashAttention-2 splits $Q$ instead. Each warp then has all the scores of its own rows, and it finishes them without the other warps.

[![One tile of scores shared by 4 warps. FlashAttention gives each warp a set of columns, so each warp has a part of O for every row, and the parts have to be added. FlashAttention-2 gives each warp a set of rows, so each warp finishes its own rows of O]({{ '/assets/images/fa2-split.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa2-split.svg' | relative_url }})

### Causal masks

A language model uses a causal mask, so a token never looks at later tokens. In about half of the tiles, every score is masked, and a kernel that works in tiles can skip them, as the first FlashAttention already does. In FlashAttention-2, the inner loop ends at the diagonal. Only the tile on the diagonal needs a mask:

```python
if j > i:
    break           # every score is masked
S = Q_i @ K[j:j+tile].T / math.sqrt(d)
if j == i:
    # later_tokens is True above the diagonal, and exp(-inf) = 0
    S = S.masked_fill(later_tokens, -math.inf)
```

[![A grid of 8 by 8 tiles under a causal mask. The tiles below the diagonal are full, the tiles on the diagonal need a mask, and the tiles above the diagonal are skipped]({{ '/assets/images/fa2-causal.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa2-causal.svg' | relative_url }})

In the paper, attention with a causal mask is 1.7 to 1.8 times faster than without one.

### Shared keys and values

In grouped-query attention, several heads of $Q$ share one head of $K$ and $V$, which makes the KV cache smaller. The kernel doesn't copy $K$ and $V$ for each head of $Q$. The blocks of all these heads read the same $K$ and $V$ from HBM, and in the backward pass, their gradients $dK$ and $dV$ are added together.

## FlashAttention-3

FlashAttention-2 reached 73% of the peak speed on the A100, and only a little over a third of it on the H100. The tensor cores of the H100 are about 3 times faster, so the same idle time costs about 3 times as much math.

Attention needs copies from HBM, products and a softmax. FlashAttention-2 does them one after the other, so the tensor cores are idle during the copies and the softmax. It also uses the product instruction of the A100, which doesn't reach the full speed of the H100.

The H100 can do all three at the same time, because two of them can run in the background:

- Its product instruction, `wgmma`, returns right away. The tensor cores compute while the warps do something else, and the warps wait for the result with a separate instruction.
- The [TMA]({{ '/notes/gpu.html#tma' | relative_url }}) copies from HBM to shared memory without keeping a warp busy.

[FlashAttention-3](https://arxiv.org/abs/2407.08608) (Shah and others, 2024) uses both. It overlaps the copies with the math by giving them to different warps, and it overlaps the softmax with the products by working on two tiles at a time.

### Warp roles

If the same warps start the copies and do the math, the next copy has to wait until they are done with the current step. FlashAttention-3 splits the two jobs. One group of 4 warps, the producer, only starts TMA copies of $K$ and $V$. The other groups, the consumers, only compute.

The producer and the consumers share a few buffers in shared memory. With $s$ buffers, tile $j$ goes into buffer $j \bmod s$, so each buffer is filled again as soon as the consumers are done with it.

[![Warp roles in one SM, with three buffers in shared memory. The producer, a group of 4 warps, starts the TMA copies and computes nothing. Tile 6 of K and V is being copied from HBM into buffer 0. Tile 4 is in buffer 1, and the consumers are using it. Tile 5 is in buffer 2, and it is ready for the next step. When the consumers finish tile 4, buffer 1 is free for tile 7]({{ '/assets/images/fa3-roles.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa3-roles.svg' | relative_url }})

```python
# producer warps
for j in range(tiles):
    wait_until_free(j % s)
    start_copy(K[j], V[j], j % s)  # returns right away

# consumer warps
for j in range(tiles):
    wait_until_full(j % s)         # the copy has landed
    compute(j % s)
    mark_free(j % s)
```

The producer works ahead until all the buffers are full, and then it waits for a free one. A slow copy therefore delays the consumers only when they have used up every tile that was ready. In the paper's test, the separate roles make the kernel 16% faster.

The split also leaves more registers for the consumers. A warp that only starts copies needs few registers, so at the start of the kernel the producer gives most of its registers back, and the consumers take them. They need the space, because on the H100 the products write their results to registers.

The backward pass has a third role. Many blocks add to the same rows of $dQ$ in HBM and get in each other's way, so one warp does only these adds, and the other warps go on with the next tile.

### How long the softmax takes

With the copies in the background, the tensor cores still wait for the softmax. The softmax is less than 1% of the math, but its exponentials run on the special function unit, which is far slower than the tensor cores. In one tick, the tensor cores of an H100 SM do 4,096 operations, and the special function unit computes 16 exponentials.

Each score needs $4d$ operations for the two products and one exponential, so the times for one score, in ticks, are

$$
t_{\text{products}} = \frac{4d}{4096} = \frac{d}{1024}, \qquad t_{\text{exp}} = \frac{1}{16}, \qquad \frac{t_{\text{exp}}}{t_{\text{products}}} = \frac{64}{d}
$$

The ratio is the same for every score, so no tile size makes the softmax cheaper, and only the head dimension counts. With $d = 128$, the exponentials take half as long as the two products, which is as long as one of them. With $d = 64$, they take as long as both. With FP8 inputs, the products are twice as fast, so the ratio doubles.

If the steps run one after the other, the tensor cores are idle for a third of the time with $d = 128$. FlashAttention-3 fills the gap with products of another tile. The other tile can belong to a second group of warps, or it can be the next tile of the same group, and the kernel does both.

[![Three timelines for the H100, each with a row for the tensor cores and a row for the softmax. One step at a time, the tensor cores are idle during every softmax. With two groups of warps that take turns, the tensor cores are always busy. With one group that starts the next scores early, the tensor cores are busy after the first softmax]({{ '/assets/images/fa3-timeline.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa3-timeline.svg' | relative_url }})

### Two groups that take turns

FlashAttention-3 has two groups of consumer warps, each with its own rows of $Q$. While one group computes a softmax, the other one uses the tensor cores, and then they swap.

On its turn, a group computes $PV$ for its current tile and then the scores of its next tile. Both products are ready to run at that point, so the tensor cores go from one to the other without a gap. After them, the group needs a softmax before it can go on, so it hands over the tensor cores and computes the softmax during the turn of the other group. A pair of barriers makes sure that the products of the two groups don't mix.

With $d = 128$, the exponentials take half as long as a turn, so the group is ready before its next turn starts. With $d = 64$, the exponentials alone fill the whole turn, and there is no time left for the maximum and the sum. In the paper's test with $N = 8192$ and no mask, the finished kernel reaches 646 TFLOPS with $d = 128$ and only 496 with $d = 64$.

The diagram counts only the exponentials, and it shows a perfect schedule. The softmax also finds the maximum, adds up the row and converts the weights to BF16, and the two groups don't always hand over on time. The tensor cores still have gaps, and the paper reports that taking turns makes the kernel about 10% faster.

### Starting the next scores early

A single group can also overlap its own softmax with its own products. The steps of one tile have to run in order, because the softmax needs the scores and $PV$ needs the weights, but the scores of a tile don't depend on the tile before it. Each group therefore starts the scores of the next tile before it adds the current tile to the output. The softmax of the next tile then runs while the tensor cores compute $PV$ for the current one. When both methods are used together, a group still does its two products in one turn, but the scores of the next tile come first. Here is the loop of a consumer group, simplified:

```cpp
// P: weights of the current tile.  S_next, P_next: the next tile
// before the loop, P gets the weights of tile 0
for (int j = 1; j < tiles; j++) {
    wait_for_copy(j);                    // K and V of tile j
    start_product(S_next, Q, K[j]);      // returns right away
    start_product_add(O, P, V[j - 1]);   // runs after S_next
    wait_for_product(S_next);
    softmax(S_next, P_next, m, l, fix);  // runs during the O product
    wait_for_product(O);
    O *= fix;                            // correct for the new maximum
    swap(P, P_next);
}
start_product_add(O, P, V[tiles - 1]);   // the last tile
// then wait, and divide O by l
```

`fix` comes from the next tile, but it's applied to `O` after the current tile has been added. The order is right, because the weights of the current tile were computed with the old maximum, so they need the same correction as the rest of `O`.

The early start needs more registers, because the group holds the scores of one tile and the weights of another at the same time. If a block works on 128 rows of $Q$ and 128 tokens of $K$ at a time, the extra scores take 64 KB in FP32, and an SM has only 256 KB of registers. The paper also describes a version with three tiles in progress, which needs even more registers and therefore smaller tiles.

In the paper's test, the early start makes the kernel 14% faster.

### FP8

With FP8 inputs, the tensor cores are twice as fast, but the result is less exact. An FP8 number has only 3 mantissa bits, so it's rounded by up to 1/16 of its size, and a large number gets a large rounding error. $Q$ and $K$ of large models often have a few numbers that are much larger than the rest, and the errors of these few can be larger than all the other errors together. FlashAttention-3 makes the error smaller with a scale for each block and a rotation.

The scale is needed because FP8 only goes up to 448, so a matrix is divided by a number that makes its largest entry fit. With one scale for the whole matrix, a single large number makes all the others smaller, and the smallest ones can round to zero. FlashAttention-3 keeps one scale for each block of rows, so a large number only changes its own block. If the rows of $Q$ in a tile are stored as $a \hat{Q}$ and the rows of $K$ as $b \hat{K}$, the scores of the tile are

$$
S = \frac{(a\hat{Q})(b\hat{K})^\top}{\sqrt{d}} = \frac{ab}{\sqrt{d}} \, \hat{Q}\hat{K}^\top
$$

The kernel multiplies every tile by $1/\sqrt{d}$ anyway, so it multiplies by $ab/\sqrt{d}$ instead, and the scales cost nothing.

The rotation spreads the large numbers out. Before $Q$ and $K$ are stored in FP8, both are multiplied by the same random orthogonal matrix $R$, which doesn't change the scores:

$$
(QR)(KR)^\top = QRR^\top K^\top = QK^\top
$$

Each row keeps its length, but a large number in it is now shared by all $d$ entries. For example, a row with one number $x$ and zeros elsewhere becomes a row of $d$ numbers that are all around $x/\sqrt{d}$ in size. Each score is then a sum of many terms of similar size, and their rounding errors partly cancel out.

The paper tests both on random inputs with a few large numbers added. The two changes together make the error of FP8 attention 2.6 times smaller, and almost all of it comes from the rotation.

Without a mask, on long sequences, the FP8 kernel reaches about 1,000 TFLOPS with $d = 128$, and almost 1,200 when $d$ is 256.

## FlashAttention-4

On the B200, the tensor cores of each SM are twice as fast as on the H100, but the special function unit and the shared memory have the same speed as before. Here are the times for one tile of 128 by 128 scores with $d = 128$, in ticks:{% include components/sidenote.html id="sn-ticks" label="2" text="The B200 numbers are from the paper, which counts 8,192 operations per tick for the tensor cores, 16 exponentials per tick and 128 bytes per tick from shared memory. The H100 numbers use the same formulas with 4,096 operations per tick." %}

| | H100 | B200 |
|---|---|---|
| Both products | 2,048 | 1,024 |
| Exponentials | 1,024 | 1,024 |

On the B200, the ratio of the exponentials to the products is $128/d$, so with $d = 128$ they take equally long. FlashAttention-4 keeps the two groups that take turns, but a turn is now only as long as the exponentials. The rest of the softmax, e.g., finding the maximum and adding up the row, therefore makes the tensor cores wait. Reading the inputs of the products from shared memory takes 768 ticks, so shared memory is close to being a limit too.

[![A timeline for the B200. A product takes 512 ticks and the exponentials of a tile take 1,024, so after a short wait at the start, the tensor cores and the special function unit are both busy all the time]({{ '/assets/images/fa4-timeline.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa4-timeline.svg' | relative_url }})

The H100's `wgmma` instruction doesn't exist on the B200, so FlashAttention-3 can't run on it at all. [FlashAttention-4](https://arxiv.org/abs/2603.05451) (Zadouri and others, 2026) is a new kernel for the B200.

### Exponentials on the FP32 cores

The special function unit is busy all the time, but the FP32 cores can also compute an exponential, with ordinary instructions. The kernel computes $2^x$, because a float is already stored as digits times a power of 2, and $e^x$ is $2^{x \log_2 e}$. The exponent splits into a whole part and a fraction:

$$
2^x = 2^{\lfloor x \rfloor} \cdot 2^{x - \lfloor x \rfloor}
$$

The first factor is a whole power of 2, so it only adds to the exponent bits of the float. The second factor is always between 1 and 2, and a polynomial of degree 3 approximates it. Here is the function with the coefficients from the official code, which keep the largest relative error as small as possible:{% include components/sidenote.html id="sn-floor" label="3" text="The official code gets the whole part without floorf. It adds $2^{23} + 2^{22}$ to x and rounds down. A float of that size has no bits left for a fraction, so the whole part of x ends up in the lowest bits, where the shift can use it directly." %}

```cpp
__device__ float exp2_poly(float x) {
    x = fmaxf(x, -127.0f);  // smaller results are 0 anyway
    float whole = floorf(x);
    float f = x - whole;    // 0 <= f < 1
    float p = 0.0771191f;   // p = 2^f, about
    p = fmaf(p, f, 0.2275644f);
    p = fmaf(p, f, 0.6951461f);
    p = fmaf(p, f, 1.0f);
    // the exponent of a float starts at bit 23
    return __int_as_float(__float_as_int(p) + ((int)whole << 23));
}
```

The polynomial needs only three multiply-adds. In the paper's test, its result is off by at most 1 part in 11,000. The weights $P$ go into the next product as BF16, and rounding to BF16 is already off by up to 1 part in 256, so the output is almost the same as with the exact exponential.

The kernel computes only 10 to 25% of the exponentials of each row with the polynomial, at the same time as the special function unit computes the others. If a quarter of them move to the FP32 cores, the special function unit needs a quarter less time, which makes room for the rest of the softmax. Moving all of them could be slower, because the polynomial needs more registers than the single instruction for the special function unit, and the softmax of the B200 kernel has few to spare.

### Fewer corrections

The kernel corrects `o` every time the maximum grows, which costs one multiplication for each number of `o`. The maximum only has to keep the exponentials from getting too large, and it cancels in $o / \ell$, so it doesn't have to be exact. FlashAttention-4 updates it only when the new maximum is larger by more than $\log 256$:

```python
m_new = torch.maximum(m, S.amax(1, keepdim=True))
# keep the old m when the change is small
m_new = torch.where(m_new - m > math.log(256), m_new, m)
```

The 32 threads of a warp run the same instructions, so all of them correct their rows when any one of them needs it. Without the threshold, a small rise in a single row is enough to make the whole warp correct. With it, only a rise by more than $\log 256$ counts, so far fewer tiles need a correction.

An exponential can now be as large as 256 instead of 1. The limit comes from the number format of $P$. The weights go into the product as BF16 or FP16, and the largest number in FP16 is just below $2^{16}$, so $256 = 2^8$ is safe.

The result doesn't change, because `o` and `l` use the same `m`. The backward pass doesn't change either, since $L = m + \log \ell$ is the logarithm of the sum of all $e^s$, whichever `m` was used.

### Tensor memory

On the B200, the products write to [tensor memory]({{ '/notes/tensor-cores.html#kernel-17-tcgen05-and-tensor-memory' | relative_url }}) instead of registers. Each block works on two tiles of rows, and with $d = 128$, their outputs in FP32 take half of the 256 KB. The other half has room for the scores of both tiles in FP32. The weights are in BF16, which is half the size, so the kernel writes $P$ over the $S$ that it came from. The scores of the next tile have to wait until $PV$ has read $P$, so FlashAttention-4 doesn't start them early as FlashAttention-3 does.

The registers are then free for the softmax, and the block has four groups of 4 warps:

- One group starts the copies and the products.
- Two groups compute the softmax, one for each tile.
- One group corrects the output, so the softmax groups don't have to wait for the correction. On the H100, `O` was in the registers of the softmax warps, so they had to do it themselves.

### The backward pass on two SMs

In the backward pass, shared memory is the slowest part. On the B200, its reads and writes take about 30% longer than the five products of a tile, for two reasons:

- The products have ten inputs, and eight of them come from shared memory. Only $P$ for $dV$ and $dS$ for $dK$ are read from tensor memory.
- Some results go through shared memory too. Tensor memory holds $dS$ with one row for each token of $K$, which is the order that $dK$ needs, but $dQ$ needs one row for each token of $Q$. The kernel therefore writes $dS$ to shared memory for $dQ$. It also writes $dQ$ there in FP32, so that the TMA can add it to HBM.

When [two SMs share a tile]({{ '/notes/tensor-cores.html#kernel-20-two-sms-share-a-tile' | relative_url }}), each block has its own 128 tokens of $K$ and $V$, and both work on the same 128 tokens of $Q$. Each SM holds only half of one input of each product, so it reads less from shared memory.

$dQ$ doesn't fit the split. The tiles of $S$, $dP$, $dV$ and $dK$ can all be cut between the tokens of $K$, so each block makes the part of its own tokens. $dQ$ has one row for each token of $Q$, and each number of it is a sum over the tokens of $K$, which are split between the blocks. Each block would have half of every sum, and both would add to the same 128 rows in HBM.

[![Two ways to compute 128 rows of dQ on two SMs. Without an exchange, dS is cut into a left and a right half, one for each SM, so each SM has a part of the sum for all 128 rows of dQ and adds 128 rows to HBM. After the SMs exchange half of dS, it is cut into an upper and a lower half, so each SM has the sum over all 256 tokens for 64 rows and adds only those to HBM]({{ '/assets/images/fa4-dq.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/fa4-dq.svg' | relative_url }})

The two blocks therefore exchange half of $dS$ through shared memory, which an SM can read from another SM of its cluster. One block then has the upper 64 rows for all 256 tokens of $K$, and the other has the lower 64 rows. Each block sums its rows over all 256 tokens on the chip and adds 64 rows to $dQ$ in HBM instead of 128, so it makes half as many atomic adds. With both changes, shared memory takes only about 5% longer than the products.

The softmax overlaps with the products in a similar way to the early start of FlashAttention-3. While the softmax of one tile runs, the tensor cores compute $dQ$ and $dK$ of the tile before it.

### The same gradients in every run

A sum of floats is rounded after every add, so the result depends on the order of the adds. The blocks finish in a different order in each run, so the atomic adds give a slightly different $dQ$ each time.

FlashAttention-4 has a mode that gives the same gradients in every run. The blocks that add to the same rows of $dQ$ do it in a fixed order. Each block waits until a counter in HBM shows its turn, adds its part and raises the counter. A block that waits does no work, so the kernel chooses the order so that, under a causal mask, no block has to wait before its first add. The mode is still slower. In the paper's test, it reaches up to 75% of the speed of the backward pass that runs each tile on one SM.

### The order of the tiles

With a causal mask, the block for the first rows of $Q$ goes through only the first tiles of $K$, and the block for the last rows goes through all of them. If the blocks start from the first row, the longest ones start last, and many SMs are idle while the last blocks finish. FlashAttention-4 starts the longest blocks first.

Starting the longest blocks of the whole batch first would be a mistake, though. They belong to many different heads, and the $K$ and $V$ of all these heads don't fit in the L2 cache, so the blocks would have to read them from HBM. The kernel therefore takes only as many heads at a time as fit in the L2 cache, and it starts the longest blocks of those heads first.

In the paper's test on an H200, the new order alone made attention 4 to 8% faster.

## Results

The table has the forward speeds from the papers for $N = 8192$ and $d = 128$, in TFLOPS.{% include components/sidenote.html id="sn-flops" label="4" text="The papers count $4N^2d$ operations for each head and half as many with a causal mask. The A100 and H100 runs use 16 heads and 16,384 tokens in each batch, and the B200 runs use 32,768 tokens." %}

| GPU | Peak | Kernel | No mask | Causal mask |
|---|---|---|---|---|
| A100 | 312 | Standard attention | 67 | 19 |
| | | FlashAttention | 72 | 70 |
| | | FlashAttention-2 | 224 | 200 |
| H100 | 989 | Standard attention | 139 | 35 |
| | | FlashAttention-2 | 370 | 333 |
| | | FlashAttention-3 | 646 | 602 |
| B200 | 2,250 | FlashAttention-2 | 427 | 395 |
| | | FlashAttention-4 | 1,579 | 1,426 |

## References

1. [Dao and others, FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
2. [Dao, FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
3. [Shah and others, FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
4. [Zadouri and others, FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451)
5. [Milakov and Gimelshein, Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
6. [The FlashAttention code](https://github.com/Dao-AILab/flash-attention)
