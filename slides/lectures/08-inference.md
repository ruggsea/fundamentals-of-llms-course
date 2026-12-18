<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Advanced Machine Learning · Lecture 8 · 10 Dec · SR 127.11</p>

# Inference

<p class="tagline">Decoding is memory-bound: producing one token reads every weight. Most of inference engineering is moving fewer bytes per token.</p>
<p class="kicker">Jana Lasser · Ruggero Marino Lazzaroni · Lorenz Prattes<br>Uni Graz · Winter 2026/27 · DAT.C3111UB</p>
</div>
<div class="pic" style="background-image:url(assets/babbage.jpg)"></div>

---

<p class="kicker">Training seeds</p>

## Three seeds of the same training code spread by 0.005 bits per byte.

| seed | held-out bits per byte | perplexity per token |
|---|---|---|
| 0 | 1.1413 | 19.53 |
| 1 | 1.1463 | 19.79 |
| 2 | 1.1421 | 19.57 |

Identical code, identical tokenizer and identical token budget differ by **0.005** bits per byte from random initialisation and batch order alone. Single-seed gaps inside that band cannot separate two architectures.

<p class="caption">Reference 1.1M-parameter model, n = 3 seeds, 2.0M training tokens each.</p>

Note: Lecture 9 next week formalises evaluation variance, bootstrap intervals over test items and seed reporting. Transition to today's topic: the A1 checkpoints sit on disk at 27,795,968 parameters (111.2 MB in float32). What actually happens on the GPU when that trained model generates text?

---

<p class="kicker">Prefill and decode · 1</p>

## Prefill multiplies a matrix of tokens; decode multiplies one vector per pass.

<div class="mflow">
  <span class="mlabel">Prefill (512 tok):</span>
  <div class="tbox batch">X<sub>prompt</sub><span class="tdim">[1, 512, 512]</span></div>
  <span class="mop">@</span>
  <div class="tbox wt">W<sub>gate</sub><span class="tdim">[512, 1408] · 2.88 MB</span></div>
  <span class="bus-strip">1 weight read</span>
  <div class="tbox batch">H<span class="tdim">[1, 512, 1408]</span></div>
</div>

<div class="mflow" style="margin-top:0.55em;">
  <span class="mlabel">Decode (1 tok):</span>
  <div class="tbox vec">x<sub>new</sub><span class="tdim">[1, 1, 512]</span></div>
  <span class="mop">@</span>
  <div class="tbox wt">W<sub>gate</sub><span class="tdim">[512, 1408] · 2.88 MB</span></div>
  <span class="bus-strip">1 weight read / token</span>
  <div class="tbox vec">h<span class="tdim">[1, 1, 1408]</span></div>
</div>

In our 27.8M A1 model (`8` layers, width `512`, SwiGLU width `1,408`), prefill reuses one read of all `111.2 MB` of float32 weights across `512` tokens (`10,700 tok/s` on M4 GPU). Decode streams all `111.2 MB` again for every single generated token.

Note: Dimensions come straight from practicals/assignment1/code/model.py: hidden = 64 * ceil((8 * 512 / 3) / 64) = 1,408, so each gate, up and down matrix holds 512 * 1,408 = 720,896 float32 parameters = 2.88 MB. Prefill is parallel matrix-matrix multiplication, just like a training forward pass. Decode is sequential matrix-vector multiplication because token t+1 does not exist until token t has been sampled.

---

<p class="kicker">Prefill and decode · 2</p>

## On `nvtop`, prefill pins compute cores while batch-1 decode pins the memory bus.

<div id="nvtop-demo">
  <div class="demo-bar">
    <span>Inspect GPU phase:</span>
    <button class="demo-btn" data-nvmode="prefill">Prefill (512 prompt tokens)</button>
    <button class="demo-btn active" data-nvmode="decode1">Decode (batch 1, 1 token/pass)</button>
    <button class="demo-btn" data-nvmode="decode32">Decode (batch 32 users)</button>
  </div>
  <div class="nvtop-card">
    <div class="nv-hdr"><span class="nv-mode-title">DECODE · batch = 1, 1 new token per pass ([1, 1, 512])</span><span>A1 27.8M · RTX 2080 Ti / H100</span></div>
    <div class="nv-row"><span class="nv-lbl">SM Compute</span><span class="nv-track"><span class="nv-fill nv-sm-fill red" style="width:2%"></span></span><span class="nv-pct nv-sm-pct">2%</span></div>
    <div class="nv-row"><span class="nv-lbl">Mem Bus BW</span><span class="nv-track"><span class="nv-fill nv-bw-fill red" style="width:96%"></span></span><span class="nv-pct nv-bw-pct">96%</span></div>
    <div class="nv-foot nv-mode-note">MEMORY-BOUND: math cores sit idle &gt;98% of the step waiting for all 27.8M weights to cross the bus for 1 token.</div>
  </div>
  <div class="vram-row">
    <div class="vram-title"><span>nvidia-smi VRAM allocation</span><span>Weights (black) vs KV cache (red)</span></div>
    <div class="vram-bar">
      <span class="vram-w nv-vram-w" style="width:10%">Weights</span>
      <span class="vram-kv nv-vram-kv" style="width:2%">KV</span>
      <span class="vram-free">Free VRAM</span>
    </div>
  </div>
</div>

Note: Point out a classic trap: nvidia-smi's "GPU-Util 99%" only reports that a CUDA kernel is resident on the device, even when 98% of clock cycles are stalled waiting on GDDR6/HBM memory reads. Profilers and nvtop separate compute-core utilisation from memory-bus bandwidth. Click between the three modes: prefill saturates compute; batch-1 decode starves compute and pins the memory bus; batching 32 users raises compute utilisation while growing the KV cache in VRAM.

---

<p class="kicker">Memory wall · 1</p>

## A GPU performs dozens to hundreds of operations in the time it reads one byte.

<div class="cols equal">
<div class="nvtop-card">
  <div class="nv-hdr"><span>GSC1 · RTX 2080 Ti (fp32, A1 card)</span><span>11 GB</span></div>
  <div>Compute peak: <strong>13.45 TFLOP/s</strong> (fp32)</div>
  <div>Memory bus: <strong>0.616 TB/s</strong> (GDDR6)</div>
  <div style="margin-top:0.4em; color:#d8a648;">Ridge: 13.45 / 0.616 = <strong>22 FLOPs / byte</strong></div>
</div>
<div class="nvtop-card">
  <div class="nv-hdr"><span>Server · NVIDIA H100 SXM (bf16)</span><span>80 GB</span></div>
  <div>Compute peak: <strong>989 TFLOP/s</strong> (bf16)</div>
  <div>Memory bus: <strong>3.35 TB/s</strong> (HBM3)</div>
  <div style="margin-top:0.4em; color:#d8a648;">Ridge: 989 / 3.35 = <strong>295 FLOPs / byte</strong></div>
</div>
</div>

Compute throughput grew much faster across GPU generations than memory bandwidth. An H100 must perform **295** floating-point operations on every fetched byte just to keep its arithmetic units busy.

<p class="caption">RTX 2080 Ti whitepaper (13.45 TFLOP/s fp32, 616 GB/s); H100 SXM dense bf16 specifications as in CS336 lecture 10.</p>

Note: Ridge point = peak FLOP/s divided by peak memory bandwidth in bytes/s. Notice how moving from the 2018 RTX 2080 Ti (fp32) to an H100 (bf16 tensor cores) multiplied compute 73x while memory bandwidth grew only 5.4x, pushing the ridge point from 22 to 295 FLOPs per byte.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Memory wall · 2</p>

## Writing one token at batch 1 cannot go faster than reading all weights once.

<div data-id="readbound">

$$ \text{A1 27.8M (fp32, 2080 Ti):}\quad \frac{27.8\times 10^6 \text{ params} \times 4\text{ bytes}}{616\text{ GB/s}} = 0.180\text{ ms} $$

$$ \text{Llama 3 8B (bf16, H100):}\quad \frac{8.03\times 10^9 \text{ params} \times 2\text{ bytes}}{3.35\text{ TB/s}} = 4.80\text{ ms} \;\Rightarrow\; \le 209\text{ tok/s} $$

</div>

<p class="inwords">Formula key: (parameter count × bytes per parameter) ÷ memory bandwidth = minimum seconds to haul all weights onto the chip once. For Llama 3 8B in bf16 (2 bytes), 16.06 GB ÷ 3.35 TB/s = 0.0048 s (4.80 ms) per token, and 1 s ÷ 0.0048 s = 209 tokens/s max.</p>

Note: Float32 uses 4 bytes per weight (27,795,968 * 4 = 111.18 MB); bfloat16 uses 2 bytes per weight (8.03B * 2 = 16.06 GB). Both timings count weight reads alone, ignoring KV cache reads and kernel launch latency.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Memory wall · 2</p>

## Writing one token at batch 1 cannot go faster than reading all weights once.

<div data-id="readbound">

$$ \text{Weight read: } 4.80\text{ ms} \qquad\text{vs}\qquad \text{Math (2 FLOPs/param): } \frac{2 \times 8.03\times 10^9\text{ FLOPs}}{989\text{ TFLOP/s}} = 0.016\text{ ms} $$

</div>

<div class="vram-row" style="margin-top:0.5em;">
  <div class="vram-title"><span>One batch-1 decode step drawn to scale (300 : 1)</span><span>99.7% waiting on memory · 0.3% computing</span></div>
  <div class="vram-bar">
    <span class="vram-kv" style="width:99.3%">4.80 ms streaming weights from HBM</span>
    <span class="vram-w" style="width:0.7%; padding:0;"></span>
  </div>
</div>

<p class="inwords">Formula key: each of the 8.03 billion weights does 1 multiply + 1 add = 2 FLOPs per token, so 16.06 billion FLOPs ÷ 989 trillion FLOPs/s = 0.016 ms (the tiny black sliver on the right — 300× shorter than the 4.80 ms memory read; 44× on our A1 model).</p>

Note: Forward-pass compute is 2 FLOPs per parameter per token (one multiply, one accumulate). On our A1 27.8M model in fp32 on RTX 2080 Ti: 55.6 MFLOP / 13.45 TFLOP/s = 0.0041 ms of math against 0.180 ms of weight transfer (44x wait). On H100 bf16: 0.016 ms of math against 4.80 ms of weight transfer (300x wait).

---

<p class="kicker">Arithmetic intensity · 1</p>

## Batching shares one weight fetch across tokens from many concurrent users.

<div class="cols equal">
<div class="nvtop-card" style="background:#eae2cc; color:#26221e;">
  <div style="font-weight:700; margin-bottom:0.35em;">Batch 1 (one user decoding)</div>
  <div class="mflow" style="font-size:0.92em;">
    <div class="tbox vec">x<span class="tdim">[1, 512]</span></div>
    <span class="mop">@</span>
    <div class="tbox wt">W<sub>gate</sub><span class="tdim">[512, 1408]</span></div>
  </div>
  <div>Fetch <strong>2.88 MB</strong> (fp32) once &rarr; serve <strong>1</strong> token (1.44M FLOPs).</div>
</div>
<div class="nvtop-card" style="background:#eae2cc; color:#26221e; border-left-color:#2a4a6e;">
  <div style="font-weight:700; margin-bottom:0.35em;">Batch 32 (32 users decoding together)</div>
  <div class="mflow" style="font-size:0.92em;">
    <div class="tbox batch">X<span class="tdim">[32, 512]</span></div>
    <span class="mop">@</span>
    <div class="tbox wt">W<sub>gate</sub><span class="tdim">[512, 1408]</span></div>
  </div>
  <div>Fetch the <strong>same 2.88 MB</strong> once &rarr; serve <strong>32</strong> tokens (46.1M FLOPs).</div>
</div>
</div>

Same weight bytes moved across the bus, thirty-two times the arithmetic.

Note: In production serving, those 32 rows come from 32 different people chatting with the server at the same millisecond, one newly decoded token per user. Next slide turns this ratio of FLOPs to bytes into one formula.

---

<!-- .slide: data-auto-animate class="roomy" -->

<p class="kicker">Arithmetic intensity · 2</p>

## For a weight matrix, work grows with $B$ while weight bytes stay fixed.

<div data-id="ai-eq">

$$ \text{FLOPs} = 2 \cdot B \cdot d_\text{in} \cdot d_\text{out} \qquad\qquad \text{Bytes} = 2 \cdot d_\text{in} \cdot d_\text{out} $$

</div>

- **Top (`FLOPs`):** each weight does `2` operations (1 multiply + 1 add) for each of the `B` tokens in flight.
- **Bottom (`Bytes`):** each `bf16` weight costs `2` bytes, fetched from VRAM **once** and shared across all `B` tokens.

Note: Here d_in * d_out is the number of weights in the matrix (e.g. 512 * 1,408 in our A1 gate layer). Reading X and writing Y are tiny whenever B is small compared with d_in and d_out.

---

<!-- .slide: data-auto-animate class="roomy" -->

<p class="kicker">Arithmetic intensity · 2</p>

## Divide FLOPs by bytes and the matrix size cancels out, leaving $B$.

<div data-id="ai-eq">

$$ \text{Intensity} = \frac{\text{FLOPs}}{\text{Bytes}} = \frac{\cancel{2} \cdot B \cdot \cancel{d_\text{in} \cdot d_\text{out}}}{\cancel{2} \cdot \cancel{d_\text{in} \cdot d_\text{out}}} = \mathbf{B} $$

</div>

- **`B = 1` (1 user decoding 1 token):** `1 FLOP/byte` &rarr; H100 needs `295`, so calculator cores sit `99.7%` idle.
- **`B = 32` (32 users batched):** `32 FLOPs/byte` &rarr; `32×` more useful work from the exact same weight read.
- **`B = 2,048` (1 user prefilling a 2,048-token prompt):** `2,048 FLOPs/byte` &rarr; past `295`, **100% compute-bound**.

Note: You do not even need to know the matrix dimensions to know the arithmetic intensity of a bf16 linear layer: it is simply B, how many tokens share one weight fetch (B/2 in float32, where each weight is 4 bytes instead of 2). That is why our A1 training runs on GSC1 (batch 32 * context 512 = 16,384 tokens per step, intensity ~ 8,192 FLOPs/byte in fp32) easily cleared the RTX 2080 Ti's ridge of 22 FLOPs/byte, whereas batch-1 decode sits at 0.5 FLOP/byte in fp32 (or 1 FLOP/byte in bf16).

---

<p class="kicker">Arithmetic intensity · 3</p>

## On the roofline, batch-1 decode sits far left and prefill sits on the ceiling.

![H100 roofline with decode and prefill marked](figures/08_roofline.png)

<p class="caption">H100 bf16 roofline: 989 TFLOP/s peak, 3.35 TB/s bandwidth, ridge at 295 FLOPs/byte (CS336 lecture 10).</p>

Note: Walk the axes first: x-axis is FLOPs per byte fetched; y-axis is achieved TFLOP/s. Along the slanted left roof, speed equals bandwidth * intensity (memory-bound). Past 295 FLOPs/byte, speed hits the flat compute roof. Batch-1 decode achieves 3.35 TFLOP/s (0.3% of the chip); batching 32 users climbs 32x up the slope; a 2,048-token prefill sits firmly on the flat compute ceiling.

---

<p class="kicker">Arithmetic intensity · 4</p>

## In attention, every user brings a private KV cache, so $B$ cancels out.

$$ \text{Attention Intensity} = \frac{\text{FLOPs}}{\text{Bytes}} = \frac{\cancel{4 \cdot B} \cdot S \cdot T \cdot \cancel{D}}{\cancel{4 \cdot B} \cdot (S + T) \cdot \cancel{D}} = \mathbf{\frac{S \cdot T}{S + T}} $$

- **`B` cancels (`S` = cached past tokens, `T` = query tokens):** `B` users do `B×` more math, and haul `B×` more private KV caches.
- **Prefill (`T = S` prompt tokens at once):** $\dfrac{S^2}{2S} = \mathbf{\dfrac{S}{2}}$ &rarr; reuses each key across `S` queries (**compute-bound**).
- **Decode (`T = 1` new token):** $\dfrac{S}{S + 1} < \mathbf{1\text{ FLOP/byte}}$ &rarr; **memory-bound at every batch size `B`**.

<p class="caption">CS336 lecture 10: FLOPs = 2BSTD (Q·Kᵀ) + 2BSTD (scores·V) = 4BSTD; bf16 bytes = 4BSD (read K, V) + 4BTD (read Q, write out).</p>

Note: Point at the cancelled B! In the FFN, User 1 and User 32 share W. In attention, User 1 cannot attend to User 32's chat history, so batching does zero byte-sharing.

---

<p class="kicker">Arithmetic intensity · 5</p>

## Batching fixes feed-forward layers; only shrinking the KV cache helps decode attention.

| sublayer | prefill ($S$ prompt tokens) | decode ($1$ new token) | why |
|---|---|---|---|
| FFN / linear projections | $B \cdot S$ | $B$ | one weight matrix $W$ shared across all $B$ users |
| attention core ($Q K^\top, P V$) | $S / 2$ | $< 1$ | each user reads their own private $(K_i, V_i)$ cache |

<div class="mflow" style="margin-top:0.45em;">
  <span class="mlabel">FFN (shared W):</span>
  <div class="tbox batch">X<sub>batch</sub><span class="tdim">[B, 512]</span></div>
  <span class="mop">@</span>
  <div class="tbox wt">1 shared W<span class="tdim">[512, 1408]</span></div>
  <span class="mlabel" style="margin-left:1.2em; width:10.5em;">Attention (private KV):</span>
  <div class="tbox vec">q<sub>1..B</sub><span class="tdim">B queries</span></div>
  <span class="mop">@</span>
  <div class="tbox kv">B separate caches<span class="tdim">B × [S, 64]</span></div>
</div>

<p class="caption">CS336 lecture 10, arithmetic_intensity_of_inference.</p>

Note: Write 4*B*S*T*D / (4*B*(S+T)*D) = S*T / (S+T) on the board so everyone watches B cancel. In the FFN, weights do not grow with B; in attention, every user in the batch brings their own conversation history K_i, V_i, so bytes scale with B right alongside FLOPs. Setting T = 1 gives S / (S + 1) < 1 FLOP/byte at any batch size. That forces our next move: shrink the KV cache itself.

---

<p class="kicker">KV cache · 1</p>

## Causal masking freezes past keys and values, so caching avoids $O(T^2)$ recomputation.

<div id="kv-demo">
  <div class="demo-bar">
    <span>Compare decode loop:</span>
    <button class="demo-btn active" data-kvmode="cached">With KV cache — O(T) projections</button>
    <button class="demo-btn" data-kvmode="uncached">No cache (A1 starter generate) — O(T²) projections</button>
  </div>
  <div class="kv-grid"></div>
  <p class="inwords kv-summary"></p>
</div>

Note: Toggle to "No cache (A1 starter generate)" to show what their A1 model.py actually does: because GPT.forward takes the full prefix ids[-512:] without a cache, generating 5 tokens runs 2+3+4+5+6 = 20 token projections (and generating 512 tokens runs ~131,000 projections instead of 512). Because causal attention prevents token j from seeing any token > j, k_j and v_j never change once computed: store them in VRAM and project only the single newest token each step.

---

<p class="kicker">KV cache · 2</p>

## Cached decode projects one new query and attends across all stored keys and values.

<div class="mflow">
  <div class="tbox vec">x<sub>t</sub><span class="tdim">[B, 1, 512]</span></div>
  <span class="mop">&rarr;</span>
  <div class="tbox vec">q<sub>t</sub><span class="tdim">[B, 8, 1, 64]</span></div>
  <span class="mop">@</span>
  <div class="tbox kv">K<sub>cache</sub><sup>&top;</sup> (append k<sub>t</sub>)<span class="tdim">[B, 8, 64, S]</span></div>
  <span class="mop">&rarr;</span>
  <div class="tbox vec">scores<span class="tdim">[B, 8, 1, S]</span></div>
  <span class="mop">@</span>
  <div class="tbox kv">V<sub>cache</sub> (append v<sub>t</sub>)<span class="tdim">[B, 8, S, 64]</span></div>
</div>

In our 8-head A1 model (`width = 512`, `head_dim = 64`), each decode step appends one `64`-number key vector and one `64`-number value vector per head in all `8` layers, then reads the whole `S`-token cache from VRAM.

Note: Trace the exact shapes from their A1 Attention.forward: during prefill of S tokens, Q, K, V all have shape [B, 8, S, 64]. During cached decode, only 1 token enters, so q_t, k_t, v_t have shape [B, 8, 1, 64]; k_t and v_t are written into slot S of pre-allocated cache tensors [B, 8, max_context, 64], avoiding torch.cat reallocations.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">KV cache · 3</p>

## Cache bytes per token are five architecture numbers multiplied.

<div data-id="kv-form">

<p class="rowlabel">Our A1 27.8M — one head, K and V in float32:</p>

$$ \underbrace{2}_{K,V} \times \underbrace{64}_{\text{head dim}} \times \underbrace{4}_{\text{bytes}} = 512 \text{ bytes} $$

</div>

<p class="inwords">In words: one key vector and one value vector of width 64 in float32 (4 bytes per float) cost 512 bytes per token.</p>

Note: Start with the exact model they trained in Assignment 1: head_dim = 512 / 8 = 64, float32 = 4 bytes.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">KV cache · 3</p>

## Cache bytes per token are five architecture numbers multiplied.

<div data-id="kv-form">

<p class="rowlabel">Our A1 27.8M — all 8 layers and 8 heads (float32):</p>

$$ \underbrace{8}_{\text{layers}} \times \underbrace{2}_{K,V} \times \underbrace{8}_{\text{KV heads}} \times \underbrace{64}_{\text{head dim}} \times \underbrace{4}_{\text{bytes}} = 32{,}768 \text{ bytes} = \mathbf{32\text{ KiB/tok}} $$

</div>

<p class="inwords">Formula key: 8 transformer layers × 2 stored vectors (Key + Value) × 8 KV heads × 64 floats per head × 4 bytes per float32 = 32,768 bytes (32 KiB, where 1 KiB = 1,024 bytes) per token: 16.4 MB for one 512-token window, and 1.05 GB across 64 concurrent users.</p>

Note: Notice the punchline already visible on our 27.8M model: at batch 64 and context 512, the KV cache (1.05 GB) is nearly 10 times bigger than the model weights themselves (111.2 MB)!

---

<!-- .slide: data-auto-animate -->

<p class="kicker">KV cache · 3</p>

## Cache bytes per token are five architecture numbers multiplied.

<div data-id="kv-form">

<p class="rowlabel">Our A1 27.8M (bf16): $8 \times 2 \times 8 \times 64 \times 2\text{ bytes} = \mathbf{16\text{ KiB/token}}$ &nbsp;·&nbsp; Llama 3 70B (bf16):</p>

$$ \underbrace{80}_{\text{layers}} \times \underbrace{2}_{K,V} \times \underbrace{8}_{\text{KV heads}} \times \underbrace{128}_{\text{head dim}} \times \underbrace{2}_{\text{bytes}} = \mathbf{320\text{ KiB/token}} $$

</div>

<p class="inwords">Same 5 factors on Llama 3 70B in bf16 (2 bytes per float): 10× more layers (80 vs 8) and 2× wider heads (128 vs 64) multiply per-token cache 20× from 16 KiB to 320 KiB (327,680 bytes per token).</p>

Note: Llama 3 70B architecture from Llama 3 paper Table 3: 80 layers, model dim 8,192, 64 query heads (head dim 128), but only 8 KV heads (grouped-query attention, two slides ahead).

---

<p class="kicker">KV cache · 4</p>

## At long context or large batch, the KV cache overtakes the weights in VRAM.

<div class="vram-row">
  <div class="vram-title"><span>Our A1 27.8M · fp32 · 1 user @ 512 ctx on RTX 2080 Ti (11 GB)</span><span>111 MB W + 16 MB KV</span></div>
  <div class="vram-bar">
    <span class="vram-w" style="width:9%">111 MB</span>
    <span class="vram-kv" style="width:3%">KV</span>
    <span class="vram-free">9.9 GB free</span>
  </div>
</div>

<div class="vram-row">
  <div class="vram-title"><span>Our A1 27.8M · fp32 · 256 concurrent users @ 512 ctx on RTX 2080 Ti (11 GB)</span><span>111 MB W + 4.19 GB KV (38× W!)</span></div>
  <div class="vram-bar">
    <span class="vram-w" style="width:9%">111 MB</span>
    <span class="vram-kv" style="width:38%">4.19 GB KV cache</span>
    <span class="vram-free">6.7 GB free</span>
  </div>
</div>

<div class="vram-row">
  <div class="vram-title"><span>Llama 3 70B · bf16 · ONE user @ 128K ctx across 3× 80 GB H100s (240 GB)</span><span>141.1 GB W + 42.9 GB KV</span></div>
  <div class="vram-bar">
    <span class="vram-w" style="width:58.8%">141.1 GB weights</span>
    <span class="vram-kv" style="width:17.9%">42.9 GB KV</span>
    <span class="vram-free">56 GB left</span>
  </div>
</div>

<p class="caption">327,680 B/tok × 131,072 tokens = 42.95 GB (decimal, 10⁹ bytes). Without grouped-query attention, that single 128K cache would be 343.6 GB.</p>

Note: Point at the second and third bars: weights are fixed once loaded, while KV memory scales linearly with batch size B AND context length S. Shrinking KV bytes per token directly multiplies how many users or tokens fit on the card.

---

<p class="kicker">Grouped-query attention · 1</p>

## Grouped-query attention shares one stored key-value head across several query heads.

<svg viewBox="0 0 1180 265" style="width:100%; max-height:310px; display:block; margin:0.2em 0;">
  <!-- Panel 1: MHA (our A1 baseline: 8 Q -> 8 KV) -->
  <g transform="translate(15,10)">
    <text x="170" y="20" text-anchor="middle" font-family="Jost, Helvetica Neue, sans-serif" font-size="18" font-weight="600" fill="#26221e">MHA (A1 baseline: 8 Q &rarr; 8 KV)</text>
    <text x="170" y="42" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" fill="#6e6860">16 KiB/tok (bf16)</text>
    <g stroke="#6e6860" stroke-width="2">
      <line x1="35" y1="82" x2="35" y2="175"/><line x1="74" y1="82" x2="74" y2="175"/>
      <line x1="113" y1="82" x2="113" y2="175"/><line x1="152" y1="82" x2="152" y2="175"/>
      <line x1="191" y1="82" x2="191" y2="175"/><line x1="230" y1="82" x2="230" y2="175"/>
      <line x1="269" y1="82" x2="269" y2="175"/><line x1="308" y1="82" x2="308" y2="175"/>
    </g>
    <g fill="#eae2cc" stroke="#26221e" stroke-width="2">
      <rect x="20" y="56" width="30" height="26"/><rect x="59" y="56" width="30" height="26"/>
      <rect x="98" y="56" width="30" height="26"/><rect x="137" y="56" width="30" height="26"/>
      <rect x="176" y="56" width="30" height="26"/><rect x="215" y="56" width="30" height="26"/>
      <rect x="254" y="56" width="30" height="26"/><rect x="293" y="56" width="30" height="26"/>
    </g>
    <g fill="#b02c20" stroke="#26221e" stroke-width="2">
      <rect x="20" y="175" width="30" height="30"/><rect x="59" y="175" width="30" height="30"/>
      <rect x="98" y="175" width="30" height="30"/><rect x="137" y="175" width="30" height="30"/>
      <rect x="176" y="175" width="30" height="30"/><rect x="215" y="175" width="30" height="30"/>
      <rect x="254" y="175" width="30" height="30"/><rect x="293" y="175" width="30" height="30"/>
    </g>
    <text x="170" y="232" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" fill="#26221e">8 KV heads stored in VRAM</text>
  </g>
  <!-- Panel 2: GQA (8 Q -> 2 KV, 4x smaller) -->
  <g transform="translate(420,10)">
    <text x="170" y="20" text-anchor="middle" font-family="Jost, Helvetica Neue, sans-serif" font-size="18" font-weight="600" fill="#b02c20">GQA (8 Q &rarr; 2 KV, 4 queries share 1)</text>
    <text x="170" y="42" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" fill="#b02c20">4 KiB/tok (4× smaller cache)</text>
    <g stroke="#b02c20" stroke-width="2">
      <line x1="35" y1="82" x2="94" y2="175"/><line x1="74" y1="82" x2="94" y2="175"/>
      <line x1="113" y1="82" x2="94" y2="175"/><line x1="152" y1="82" x2="94" y2="175"/>
      <line x1="191" y1="82" x2="249" y2="175"/><line x1="230" y1="82" x2="249" y2="175"/>
      <line x1="269" y1="82" x2="249" y2="175"/><line x1="308" y1="82" x2="249" y2="175"/>
    </g>
    <g fill="#eae2cc" stroke="#26221e" stroke-width="2">
      <rect x="20" y="56" width="30" height="26"/><rect x="59" y="56" width="30" height="26"/>
      <rect x="98" y="56" width="30" height="26"/><rect x="137" y="56" width="30" height="26"/>
      <rect x="176" y="56" width="30" height="26"/><rect x="215" y="56" width="30" height="26"/>
      <rect x="254" y="56" width="30" height="26"/><rect x="293" y="56" width="30" height="26"/>
    </g>
    <g fill="#b02c20" stroke="#26221e" stroke-width="2">
      <rect x="74" y="175" width="40" height="30"/><rect x="229" y="175" width="40" height="30"/>
    </g>
    <text x="170" y="232" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" fill="#26221e">2 KV heads stored in VRAM</text>
  </g>
  <!-- Panel 3: MQA (8 Q -> 1 KV, 8x smaller) -->
  <g transform="translate(825,10)">
    <text x="170" y="20" text-anchor="middle" font-family="Jost, Helvetica Neue, sans-serif" font-size="18" font-weight="600" fill="#26221e">MQA (8 Q &rarr; 1 shared KV)</text>
    <text x="170" y="42" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" fill="#6e6860">2 KiB/tok (8× smaller)</text>
    <g stroke="#6e6860" stroke-width="2">
      <line x1="35" y1="82" x2="171" y2="175"/><line x1="74" y1="82" x2="171" y2="175"/>
      <line x1="113" y1="82" x2="171" y2="175"/><line x1="152" y1="82" x2="171" y2="175"/>
      <line x1="191" y1="82" x2="171" y2="175"/><line x1="230" y1="82" x2="171" y2="175"/>
      <line x1="269" y1="82" x2="171" y2="175"/><line x1="308" y1="82" x2="171" y2="175"/>
    </g>
    <g fill="#eae2cc" stroke="#26221e" stroke-width="2">
      <rect x="20" y="56" width="30" height="26"/><rect x="59" y="56" width="30" height="26"/>
      <rect x="98" y="56" width="30" height="26"/><rect x="137" y="56" width="30" height="26"/>
      <rect x="176" y="56" width="30" height="26"/><rect x="215" y="56" width="30" height="26"/>
      <rect x="254" y="56" width="30" height="26"/><rect x="293" y="56" width="30" height="26"/>
    </g>
    <rect x="149" y="175" width="44" height="30" fill="#b02c20" stroke="#26221e" stroke-width="2"/>
    <text x="170" y="232" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" fill="#26221e">1 KV head stored in VRAM</text>
  </g>
</svg>

<p class="caption">Top boxes: 8 query heads (kept at full count). Bottom red boxes: stored KV heads fetched from VRAM. Ainslie et al. 2023, "GQA", EMNLP 2023, arXiv 2305.13245.</p>

Note: In PyTorch, GQA projects K and V to [B, T, n_kv_heads * head_dim], caches only those n_kv_heads in VRAM, and broadcasts them across query groups inside fast on-chip registers after the memory read. Llama 3 8B (32 Q -> 8 KV) and Llama 3 70B (64 Q -> 8 KV) both use GQA.

---

<p class="kicker">Grouped-query attention · 2</p>

## Across attention designs, KV cache size spans a 64× range on the same model depth.

<img class="fig md" src="figures/08_kv_bytes.png" alt="KV bytes per token by attention variant">

Multi-head latent attention (**MLA**, DeepSeek-V2/V3) caches one `576`-number compressed vector per layer (`90 KiB/tok`) and reconstructs keys and values on chip.

<p class="caption">80-layer, 128-head-dim bf16 shape (Llama 3 70B uses the red GQA-8 bar; MHA, MLA and MQA show the same 80 layers under alternative KV designs). DeepSeek-V2: arXiv 2405.04434.</p>

Note: Point out why MLA works so well under the roofline: because decode is starving on memory bandwidth with idle compute cores, spending a little extra matrix multiplication on chip to decompress 576 numbers back into 64 heads of K and V is virtually free in wall-clock latency while cutting KV memory 3.5x further than GQA-8.

---

<p class="kicker">Grouped-query attention · 3</p>

## A smaller KV cache fits a larger batch in VRAM, multiplying total throughput.

![Throughput vs batch size for MHA and GQA](figures/08_batch_tradeoff.png)

<p class="caption">Analytical memory-bound latency model from CS336 lecture 10 (13B shape, 1,024-token sequences, one 80 GB H100; dotted where total memory exceeds 80 GB).</p>

Note: Connect this directly back to the roofline: shrinking the KV cache by 5x lets the server raise batch size B from 64 (79.7 GB, ~2,700 tok/s) to 256 (65.6 GB, ~13,000 tok/s) before running out of VRAM, pushing the FFN layers 4x higher up the roofline slope.

---

<p class="kicker">Paged serving · 1</p>

## Pre-allocating contiguous KV buffers wasted 62–80% of cache memory; paging reaches 96%.

<img class="fig md" src="assets/papers/paged_fig2.png" alt="Kwon et al. Fig. 2: KV cache memory breakdown across Orca variants and vLLM">

vLLM splits each request's KV cache into fixed-size page blocks allocated on demand, then pairs them with continuous batching so finished requests yield their slots immediately.

<p class="caption">Kwon et al. 2023, "Efficient Memory Management for LLM Serving with PagedAttention", SOSP 2023, arXiv 2309.06180, Fig. 2; continuous batching from Yu et al. 2022 ("Orca", OSDI 2022).</p>

Note: Explain the stacked bars: green is memory holding actual past tokens; red is internal fragmentation (reserving max_context = 2,048 upfront when the user only ends up generating 90 tokens); yellow is reservation for future steps; grey is external fragmentation between uneven contiguous slabs. Paging removes contiguous reservation just like OS virtual memory pages, delivering 2-4x higher serving throughput.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Quantization · 1</p>

## Weight quantization stores small 4-bit integers plus one shared scale per group.

<div class="grid-example" data-id="q-row">
A1 gate[0, 2:6] (fp32, 32b) &nbsp;&nbsp;+0.005 &nbsp;&nbsp;−0.027 &nbsp;&nbsp;+0.059 &nbsp;&nbsp;+0.023<br>
÷ scale s = 0.059 / 7 = 0.00843<br>
stored int4 (−7 to +7, 4b) &nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">+1</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">−3</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">+7</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">+3</span><br>
dequantized on chip (× s) &nbsp;&nbsp;&nbsp;&nbsp;+0.008 &nbsp;&nbsp;−0.025 &nbsp;&nbsp;+0.059 &nbsp;&nbsp;+0.025
</div>

<p class="inwords">In words: four actual float32 weights from layer 0 of the winning A1 checkpoint shrink 8× (from 32 bits to 4 bits each) and reconstruct within 0.003 inside GPU registers.</p>

Note: Real numbers taken directly from blocks.0.gate.weight[0, 2:6] of the A1 SiLU baseline checkpoint. Emphasise how weight-only int4 (W4A16) executes: weights travel across the slow memory bus as 4-bit integers, unpack to fp16/bf16 in registers, and multiply in standard tensor cores.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Quantization · 1</p>

## Weight quantization stores small 4-bit integers plus one shared scale per group.

<div class="grid-example" data-id="q-row">
A1 gate[0, 2:6] (fp32, 32b) &nbsp;&nbsp;+0.005 &nbsp;&nbsp;−0.027 &nbsp;&nbsp;+0.059 &nbsp;&nbsp;+0.023<br>
stored int4 (−7 to +7, 4b) &nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">+1</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">−3</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">+7</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="hi">+3</span> &nbsp;&nbsp;&rarr; &nbsp;restored: +0.008, −0.025, +0.059, +0.025
</div>

$$ s = \frac{\max |w|}{7}, \qquad w_q = \operatorname{round}(w / s) \in [-7, 7], \qquad \hat{w} = w_q \cdot s $$

<p class="inwords">Symbol key: w = original float32 weight (e.g. −0.027); s = shared scale for the group (largest magnitude 0.059 ÷ 7 = 0.00843, mapping the peak onto ±7); w_q = stored 4-bit integer (round(−0.027 / 0.00843) = −3); ŵ = restored float used in registers (−3 × 0.00843 = −0.025).</p>

Note: Symmetric absmax quantization. Storing one fp16 scale (16 bits) per group of 64 weights adds only 0.25 bits per weight (4.25 bits effective).

---

<p class="kicker">Quantization · 2</p>

## One large outlier stretches the shared scale and rounds normal values to zero.

```python run
import numpy as np
clean   = np.array([0.005, -0.027, 0.059, 0.023])          # real A1 gate[0, 2:6]
outlier = np.array([0.005, -0.027, 0.059, 0.023, 1.400])   # same group + one large entry
for name, x in [("clean  ", clean), ("outlier", outlier)]:
    s = np.abs(x).max() / 7
    q = np.round(x / s).astype(int)
    print(f"{name}  scale={s:.4f}  int4={q.tolist()}  restored={(q * s).round(3).tolist()}")
```

Weight quantizers (`GPTQ`, `AWQ`) isolate weight outliers using small groups of `64–128` weights; when quantizing **activations** too (`LLM.int8()`), ~6 extreme feature channels emerging above `6.7B` parameters must stay in 16-bit while `99.9%` of the matmul runs in int8.

<p class="caption">Dettmers et al. 2022, "LLM.int8()", NeurIPS 2022, arXiv 2208.07339; Frantar et al. 2023 ("GPTQ", ICLR 2023).</p>

Note: Keep the two regimes distinct: weight-only int4 (GPTQ, AWQ, GGUF) solves weight spread with 64-element block scales and calibration nudges. Activation quantization (W8A8 in LLM.int8()) hits a structural phase shift at 6.7B parameters where 6 hidden-state dimensions jump to 20x magnitude across every layer; zeroing them degrades perplexity by 600-1000%, so mixed-precision decomposition routes those 6 columns to fp16.

---

<p class="kicker">Quantization · 3</p>

## Four-bit weights shrink model memory fourfold vs bf16 and raise the batch-1 speed ceiling.

| format | bytes / param | our A1 27.8M weights | Llama 3 8B weights | 8B batch-1 bound (1 H100) | Llama 3 70B weights |
|---|---|---|---|---|---|
| fp32 | 4.0 | **111.2 MB** (trained) | 32.1 GB | 104 tok/s | 282.2 GB |
| bf16 | 2.0 | 55.6 MB | 16.1 GB | 209 tok/s | 141.1 GB (3× H100) |
| int8 / fp8 | 1.0 | 27.8 MB | 8.0 GB | 417 tok/s | 70.6 GB (1× H100) |
| int4 | 0.5 | **13.9 MB** | 4.0 GB | **834 tok/s** | **35.3 GB (1× H100)** |

<div class="vram-row" style="margin-top:0.35em;">
  <div class="vram-title"><span>Llama 3 70B in int4 on ONE 80 GB H100 (vs 141 GB across three cards in bf16)</span><span>35.3 GB W + 42.9 GB 128K KV = 78.2 GB</span></div>
  <div class="vram-bar">
    <span class="vram-w" style="width:44.1%">35.3 GB int4 weights</span>
    <span class="vram-kv" style="width:53.6%">42.9 GB KV cache (128K context)</span>
    <span class="vram-free"></span>
  </div>
</div>

<p class="caption">Weights-only upper bounds (weight bytes / 3.35 TB/s on H100 at short context, before dequantization and KV read overhead).</p>

Note: Look at that bottom bar: int4 weights (35.3 GB) + GQA-8 KV cache (42.9 GB) together let a single 80 GB H100 serve a full 128K-token conversation on a 70B model that originally needed 485 GB (MHA + bf16). Every byte-saving lever from the last 20 slides stacks multiplicatively.

---

<p class="kicker">Sampling · 1</p>

## Greedy decoding picks the highest-scoring token every step, and locks into loops.

> Graz is a city in Austria that has an extensive history of its own, its history and its history. The city is known for its **historic buildings, historic buildings, historic buildings, historic buildings, historic buildings, historic buildings, historic buildings…**
> <cite>Winning 27.8M A1 checkpoint (baseline SiLU), greedy decoding (τ → 0) from "Graz is a city in Austria"</cite>

Once a phrase slightly boosts its own repeat probability, choosing `argmax` deterministically repeats the cycle forever. Larger models degenerate the same way under greedy and beam search.

<p class="caption">Reproducible with tools.py generate best.pt --prompt "Graz is a city in Austria" --temperature 0. Holtzman et al. 2020, ICLR 2020, arXiv 1904.09751.</p>

Note: Real output generated directly from the A1 SiLU baseline checkpoint (27.8M parameters, 500M FineWeb tokens). Holtzman et al. 2020 Figure 1 shows GPT-2 Large doing the exact same thing under 32-beam search.

---

<!-- .slide: data-auto-animate class="roomy" -->

<p class="kicker">Sampling · 2</p>

## Temperature divides the logits before softmax turns them into probabilities.

<div data-id="temp-eq">

$$ p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}} $$

</div>

<p class="inwords">Symbol key: z_i = raw next-token score (logit) for candidate i ("you " = 5.42, "people " = 5.31, "you can " = 4.91, "students " = 3.80); V = 4,096 vocabulary tokens; p_i = probability of picking token i (e raised to z_i makes all scores positive, and dividing by the sum across all 4,096 tokens makes them add to 1).</p>

Note: All four numbers are the actual top logits of the winning A1 27.8M checkpoint on the prompt "A library is a place where " (trailing space included, matching the course byte-BPE word boundary).

---

<!-- .slide: data-auto-animate class="roomy" -->

<p class="kicker">Sampling · 2</p>

## Temperature divides the logits before softmax turns them into probabilities.

<div data-id="temp-eq">

$$ p_i(\tau) = \frac{e^{z_i / \tau}}{\sum_{j=1}^{V} e^{z_j / \tau}} $$

</div>

<p class="inwords">Symbol key: τ (tau) = temperature knob dividing every logit z_i before exponentiating. Low τ = 0.4 stretches the 0.11 score gap between "you " (5.42) and "people " (5.31) to 0.28 so top words dominate; τ = 1.0 leaves scores untouched; high τ = 1.6 shrinks score gaps and flattens probability into the 4,096-token tail.</p>

Note: As tau approaches 0, all mass collapses onto the single argmax token (greedy decoding). At tau = 1.0, you sample the model's exact learned distribution. High tau alone risks sampling implausible subwords from the 4,000-token tail, which motivates top-p next.

---

<p class="kicker">Sampling · 3</p>

## Top-$p$ keeps the smallest set of top tokens whose probabilities reach $p$, pruning the tail.

<div id="sample-demo">
  <div class="demo-bar">
    <label>Temperature &tau; = <strong class="sd-tau-val">0.80</strong> <input type="range" class="sd-tau" min="0.20" max="1.80" step="0.05" value="0.80"></label>
    <label style="margin-left:0.8em;">Top-p = <strong class="sd-p-val">0.85</strong> <input type="range" class="sd-p" min="0.20" max="1.00" step="0.05" value="0.85"></label>
    <button class="demo-btn active sd-draw" style="margin-left:0.8em;">sample token &blacktriangleright;</button>
    <span class="sd-picked" style="color:var(--r-link-color); font-family:var(--r-code-font);"></span>
  </div>
  <div class="sd-bars"></div>
</div>

<p class="caption">Actual top-8 logits of the winning 27.8M A1 checkpoint after "A library is a place where " (normalised over top 8 for visual clarity; red = retained nucleus, grey = zeroed before renormalising). Holtzman et al. 2020.</p>

Note: Drag tau down to 0.25 to watch the nucleus shrink to 2 tokens ("you " and "people "); drag tau up to 1.50 to watch it widen across 6+ tokens while top-p still blocks the long tail. Unlike top-k (fixed count), top-p adapts dynamically to model certainty at each position.

---

<p class="kicker">Sampling · 4</p>

## Across temperatures, the same A1 logits shift from a two-word choice to a broad distribution.

![Real A1 27.8M next-token distribution at three temperatures](figures/08_temperature.png)

<p class="caption">Winning 27.8M A1 checkpoint on "A library is a place where " (top-6 whole-word candidates; red bars lie inside top-p = 0.85).</p>

Note: Static companion to the live slider so the PDF handout carries all three regimes side by side. Note that temperature and top-p add virtually zero latency (one 4,096-element vector op after reading 111 MB of weights). Mention speculative decoding in one sentence if asked: a small draft model proposes ~4 tokens and the large target model verifies all 4 in a single parallel prefill-like pass (2-3x speedup, exact target distribution).

---

<p class="kicker">Sampling · 5</p>

## With temperature and top-$p$, the 27.8M A1 model generates fluent sentences without looping.

```python
for _ in range(max_new_tokens):
    logits, _ = model(ids[:, -model.config.context:])
    probs = F.softmax(logits[0, -1].float() / tau, dim=-1)
    sorted_p, order = torch.sort(probs, descending=True)
    keep = (torch.cumsum(sorted_p, dim=-1) - sorted_p) < top_p
    kept_p = (sorted_p * keep) / (sorted_p * keep).sum()
    next_id = order[torch.multinomial(kept_p, 1)]
    ids = torch.cat([ids, next_id[None]], dim=1)
```

<pre class="output fragment">Graz is a city in Austria, and is located in the city centre.
The city centre is about 35 miles from Denmark and features a beachfront with sandy beaches and a quiet resort system.</pre>

<p class="caption">Actual output from the winning 27.8M A1 checkpoint (τ = 0.8, top-p = 0.9, seed 2) on the exact same prompt that looped under greedy decoding.</p>

Note: Same checkpoint, same prompt ("Graz is a city in Austria"): sampling breaks the "historic buildings" cycle completely, revealing what a 27.8M model trained on 500M tokens of FineWeb learned (clean English grammar and travel-article cadence, zero world map). And that sets up next week's lecture cleanly: how do we actually measure whether one model knows more or writes better than another?

---

<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Next week · 17 Dec · SR 127.11</p>

# Evaluation

<p class="tagline">Perplexity, benchmarks and LLM judges measure different things, and every score carries variance.</p>
<p class="kicker">Thursdays 15:15 · SR 127.11 · Leechgasse 34</p>
</div>
<div class="pic" style="background-image:url(assets/luyken.jpg)"></div>

---

<p class="kicker">Reading</p>

## Reading for this week.

<img class="sticker br sm" src="stickers/owl.png">

- Read Raschka, [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms).
- Read Raschka, [A Visual Guide to Attention Variants in Modern LLMs](https://magazine.sebastianraschka.com/p/visual-attention-variants).
- Work through the Scaling book, [ch. 7: All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference).
- Read CS336, [lecture 10: inference](https://github.com/stanford-cs336/lectures/blob/main/lecture_10.py).
- Skim Dettmers et al. 2022, [LLM.int8()](https://arxiv.org/abs/2208.07339), and Kwon et al. 2023, [PagedAttention](https://arxiv.org/abs/2309.06180).

Note: Scaling book chapter 7 and CS336 lecture 10 cover the arithmetic-intensity and KV-cache sizing derivations step by step.
