<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Advanced Machine Learning · Lecture 7 · 3 Dec</p>

# Data mixing

<p class="tagline">Mixture and quality decide the model more than architecture does.</p>
<p class="kicker">Jana Lasser · Ruggero Marino Lazzaroni · Lorenz Prattes<br>Uni Graz · Winter 2026/27 · DAT.C3111UB</p>
</div>
<div class="pic" style="background-image:url(assets/luyken.jpg)"></div>

---

<p class="kicker">Where we are · 1</p>

## Change only the data and MMLU moves from 33 to 37.

![FineWeb vs FineWeb-Edu at 1.71B parameters](figures/07_fineweb_edu.png)

Lecture 6 ended with a grader that scores every page. This is what that grader is worth at the level of the model. MMLU and ARC are multiple-choice exams for models: school and university questions, scored as the share answered right. Lecture 9 takes them apart.
<p class="caption">Penedo et al. 2024, "The FineWeb Datasets", arXiv 2406.17557, Section 4. 1.71B model, 350B tokens. Plot: figures/07_fineweb_edu.py.</p>

Note: Explain the plot first: two bars per benchmark, the same model trained twice, once on FineWeb and once on FineWeb-Edu. MMLU is Massive Multitask Language Understanding (57 subjects); ARC is the AI2 Reasoning Challenge (grade-school science). Source: FineWeb paper Section 4: "MMLU score increases from 33% to 37%, a relative improvement of approximately 12%, and ARC score goes from 46% to 57%". The only change is the data: FineWeb-Edu is FineWeb filtered by an educational-quality classifier, keeping roughly the top tenth. Say: architecture tweaks from lecture 4 buy you a point or two; this is four and eleven. Bridge from lecture 6: last week you cleaned the web; today is which documents, from which sources, how often and in what order. Also from the paper: FineWeb-Edu reaches Matrix's final MMLU "with almost 10x fewer tokens" (33.6% at 38B tokens vs ~300B).

---

<p class="kicker">Where we are · 2</p>

## Meta says the Llama 3 gains came from data and scale.

> Llama 3 uses a standard, dense Transformer architecture. It does not deviate significantly from Llama and Llama 2 in terms of model architecture; our performance gains are primarily driven by improvements in data quality and diversity as well as by increased training scale.
> <cite>Llama Team, "The Llama 3 Herd of Models", 2024, Section 3.2</cite>

<p class="caption">One line below the quote, in a smaller size: taken on trust, because Meta published no ablation that separates data from scale.</p>

Note: Quote verbatim from arXiv 2407.21783, Section 3.2 (first paragraph). Taken on trust: this is Meta's own attribution; they did not publish an ablation that separates data from scale.

---

<!-- .slide: class="divider" data-background-image="assets/stradanus.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 1</p>

## Weights decide how often each source is read.
</div>

Note: And then? Last week ended with a clean corpus. The corpus is not one thing but a stack of sources, and the recipe that decides how often we read each one is a list of weights. First, what a weight is.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Sources and epochs · 1</p>

## A mixture says where each of 100 training tokens comes from.

<div class="grid-example" data-id="mix" style="min-height: 9em">
Common Crawl &nbsp;·&nbsp; 67
</div>

Note: Build this up one line per click. The example is LLaMA 1 (Touvron et al. 2023, Table 1), the public mix everyone copied. Start with the web: two thirds of every hundred tokens.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Sources and epochs · 1</p>

## A mixture says where each of 100 training tokens comes from.

<div class="grid-example" data-id="mix" style="min-height: 9em">
Common Crawl &nbsp;·&nbsp; 67<br>
C4 &nbsp;·&nbsp; 15<br>
GitHub &nbsp;·&nbsp; 4.5<br>
Wikipedia &nbsp;·&nbsp; 4.5<br>
Books &nbsp;·&nbsp; 4.5
</div>

Note: Three small sources at the same weight. Ask: which of these three is smallest on disk? (Wikipedia, 83 GB.) Keep the answer for two slides.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Sources and epochs · 1</p>

## A mixture says where each of 100 training tokens comes from.

<div class="grid-example" data-id="mix" style="min-height: 9em">
Common Crawl &nbsp;·&nbsp; 67<br>
C4 &nbsp;·&nbsp; 15<br>
GitHub &nbsp;·&nbsp; 4.5<br>
Wikipedia &nbsp;·&nbsp; 4.5<br>
Books &nbsp;·&nbsp; 4.5<br>
ArXiv &nbsp;·&nbsp; 2.5<br>
StackExchange &nbsp;·&nbsp; 2<br>
<span class="hi">total &nbsp;·&nbsp; 100</span>
</div>

These seven numbers are the whole recipe. They were set by hand.

Note: Touvron et al. 2023, "LLaMA", arXiv 2302.13971, Table 1. 1.4T training tokens. The paper gives no ablation for the weights. RedPajama v1 is an open copy of this mix (1.2T tokens).

---

<p class="kicker">Sources and epochs · 2</p>

## A small source with a big weight gets read more than once.

4.5% of 1.4T training tokens is **63B** tokens drawn from each of these two sources.

<div class="cols">
<div>

**Wikipedia**

- Wikipedia holds about **26B** tokens.
- So the model reads it **2.45** times.

</div>
<div>

**GitHub**

- GitHub holds about **98B** tokens.
- So the model reads only **0.64** of it, once.

</div>
</div>

Same weight: Wikipedia is read 2.45 times, and a third of GitHub is never read.

Note: Epoch counts are LLaMA Table 1. The source sizes in tokens are derived from them (63B / 2.45 ≈ 26B; 63B / 0.64 ≈ 98B); the paper gives disk sizes, 83 GB and 328 GB. Point: they did not even use all the code they had.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Sources and epochs · 3</p>

## You set the weight; the epoch count follows from the source size.

<div data-id="epochs">

$$ \text{tokens drawn}_d = w_d \cdot D $$

</div>

<p class="inwords">In words: w_d is the weight of source d and D is the total number of training tokens. Wikipedia's weight 0.045 times D = 1.4T training tokens is 63B tokens drawn from Wikipedia.</p>

Note: $w_d$ is a share, between 0 and 1. $D$ is the same letter as in lecture 5's 6ND: the training tokens.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Sources and epochs · 3</p>

## You set the weight; the epoch count follows from the source size.

<div data-id="epochs">

$$ \text{epochs}_d = \frac{w_d \cdot D}{U_d} $$

</div>

<p class="inwords">In words: U_d is the number of unique tokens source d holds. 63B tokens drawn, divided by the 26B tokens Wikipedia holds, is 2.45 passes. One pass over a source is one epoch.</p>

Note: Upweight a small source and you repeat it. Downweight a big one and you never see most of it. $U$ comes back in part 4 as the unique tokens in the repetition formula.

---

<p class="kicker">Sources and epochs · 4</p>

## A few lines turn a mixture into tokens and epochs.

```python run
D = 1.4e12                                   # LLaMA 1: 1.4T training tokens
mix  = {"web": 0.67, "C4": 0.15, "GitHub": 0.045, "Wikipedia": 0.045}
size = {"web": 853e9, "C4": 198e9, "GitHub": 98e9, "Wikipedia": 25.7e9}  # U_d
for d, w in mix.items():
    drawn = w * D
    print(f"{d:10s} {drawn/1e9:4.0f}B drawn   {drawn/size[d]:.2f} epochs")
```

Change Wikipedia's weight to 0.10 and run it again.

Note: Sizes in tokens are back-computed from LLaMA's Table 1 epoch column, so the output reproduces 1.10, 1.06, 0.64 and 2.45 (up to rounding). At 0.10 Wikipedia is read about 5.4 times; the repetition part says whether that still pays.

---

<p class="kicker">Sources and epochs · 5</p>

## The Pile set its weights by hand and repeated the good parts.

![The Pile components by weight with epochs](figures/07_pile_epochs.png)

<p class="caption">Gao et al. 2020, "The Pile", arXiv 2101.00027, Table 1. The 8 largest of 22 components; the other 14 summed. Plot: figures/07_pile_epochs.py.</p>

Note: Explain the plot: bar length is share of bytes, the label is how many times each component is repeated per pass over the Pile. 22 components, 825 GiB raw, 1,254 GiB effective after up-sampling. "Following Brown et al. (2020), we increase the weights of higher quality components, with certain high-quality datasets such as Wikipedia being seen up to 3 times" (Section 1). Pile-CC, the filtered Common Crawl, is 18% and is seen once. Books3 was removed in 2023 (copyright); mention if asked.

---

<!-- .slide: class="divider" data-background-image="assets/diderot.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 2</p>

## Small models can pick the weights.
</div>

Note: And then? Weights written by hand are guesses. A small model can be made to measure where it is falling behind, source by source, and that measurement can be turned into the weights.

---

<p class="kicker">Learned mixtures · 1</p>

## Llama 3 picked its mixture with small test runs.

![Llama 3 final data mix](figures/07_llama3_mix.png)

For each candidate mix, Meta trained small models and extrapolated their loss to the big model, with lecture 5's scaling-law fit. This bar is the mix that won.

<p class="caption">Llama Team 2024, arXiv 2407.21783, Section 3.1.2 "Determining the data mix". Plot: figures/07_llama3_mix.py.</p>

Note: Quote: "Our final data mix contains roughly 50% of tokens corresponding to general knowledge, 25% of mathematical and reasoning tokens, 17% code tokens, and 8% multilingual tokens." 15T tokens total. Before the mix, a topic classifier downsamples what the web over-represents, such as arts and entertainment. Meta repeated the small-model fit for several mixes and trained one larger model on the winner. Closed data, open recipe. The rest of part 2 is the literature that turns this procedure into an algorithm.

---

<p class="kicker">Learned mixtures · 2</p>

## DoReMi weights most the domain where a small model lags.

The proxy is a small model whose mixture we tune. The reference is a small model trained once on the default mixture. Both losses are measured on text neither trained on.

| domain | proxy's loss | reference loss | behind by |
|---|---|---|---|
| web | 3.4 | 3.0 | **0.4** |
| code | 2.1 | 2.0 | 0.1 |
| forum | 5.0 | 5.0 | 0.0 |

- The reference is a small model trained once on the default mix. The proxy is a second small model whose mix DoReMi tunes.
- Web is hard but learnable, since the reference does better, so it gets more weight.
- Forum text has high loss for both, so DoReMi treats it as noise and gives it no extra weight.

<p class="caption">Numbers made up for the example. DoReMi: Domain Reweighting with Minimax Optimization, Xie et al. 2023.</p>

Note: "Behind by" is DoReMi's excess loss: proxy loss minus reference loss, per domain. The high-loss-for-both case is what separates DoReMi from upweighting high loss: a plain "upweight the high loss" rule would pour weight into noise.

---

<p class="kicker">Learned mixtures · 3</p>

## One DoReMi step multiplies each weight by e to the lag.

```python run
import numpy as np
domains = ["web", "code", "forum"]
w = np.array([1/3, 1/3, 1/3])                    # start: equal weights
lag = np.array([3.4, 2.1, 5.0]) - np.array([3.0, 2.0, 5.0])   # proxy minus reference
w = w * np.exp(lag)                              # bigger lag, bigger boost
w = w / w.sum()                                  # weights sum to 1 again
print({d: round(float(x), 2) for d, x in zip(domains, w)})
```

The exponential is the smooth rule: a lag of 0.4 multiplies a weight by 1.5, a lag of 0.1 by 1.1.

Note: This is one step of the update in Xie et al. 2023, Section 2, with step size 1 and without the smoothing towards uniform they also apply. TODO: check the step size and smoothing constant against the paper before class. In the real run this happens at every training step of the proxy, and the weights are averaged over the run. Expected output: web 0.41, code 0.31, forum 0.28.

---

<p class="kicker">Learned mixtures · 4</p>

## On the Pile, DoReMi moved half the mass onto filtered web.

![DoReMi domain weights vs Pile defaults](figures/07_doremi_weights.png)

<p class="caption">Xie et al. 2023, "DoReMi", NeurIPS 2023, arXiv 2305.10429, Table 1. 280M proxy. The 8 largest of 22 domains; the other 14 summed. Plot: figures/07_doremi_weights.py.</p>

Note: The full DoReMi recipe: (1) train a small reference model on the default weights; (2) train a small proxy model, and at each step upweight the domains where it lags the reference most (the previous slide's update, which is Group DRO over domains); (3) average the weights over the proxy run; (4) train the big model on those weights and throw the proxy away. Proxy and reference: 280M parameters, main model 8B. No downstream task is used to set the weights. Explain the plot: grey is the default Pile weight per domain, red is what DoReMi learned. Pile-CC goes from 0.11 to 0.61. ArXiv, PubMed Central, USPTO, FreeLaw drop close to zero; YouTube subtitles and PhilPapers go up (inside "other 14"). Say plainly: nobody would have hand-picked this. Caveat: DoReMi's "baseline" column (0.11 for Pile-CC) is computed from the Pile after their tokenisation, which is why it differs from the 18% by bytes on the Pile slide.

---

<p class="kicker">Learned mixtures · 5</p>

## DoReMi's weights add 6.5 points and save 125k of 200k steps.

- Average one-shot accuracy over five tasks rises **6.5 percentage points** over the Pile's default weights.
- The 8B model reaches the baseline's final accuracy at step **75k** of 200k, which is 2.6x sooner in steps.
- Finding the weights cost **8%** of the large model's compute: two runs of a 280M model.

<p class="caption">Xie et al. 2023, Section 3.2, Figures 2 and 3.</p>

Note: Read the third bullet as the price. The 2.6x is in training steps, not wall clock, and the 8% is what the tuning cost. Also from Section 3.2: loss improves on all 22 domains, including the ones DoReMi downweighted ("Despite downweighting some domains, DoReMi improves log-perplexity on all domains"). A learned mix can also land back on the hand-set one: Graliński and So, Snowflake, "Recipe for Success: Blending Data for Better LLM Pretraining", Aug 2024: "DoReMi experimentation unexpectedly converged to LLaMA-like distributions, upsampling Wikipedia while downsampling STEM sources", with ablations on 350M models over 300B tokens.


---

<p class="kicker">Learned mixtures · 6</p>

## RegMix fits a curve through hundreds of tiny training runs.

![A toy RegMix: 16 runs and a fitted curve](figures/07_regmix_toy.png)

Each dot is one tiny training run. Fitting a curve through the dots is a regression. The mix at its lowest point is the one you train the real model on.

- 512 runs of a 1M model on 1B tokens, then one 1B model on 25B tokens: the best of **64** candidate 1B models.
- At the target scale, a law fitted on 70M runs reaches the default mixture's loss in **73%** of the steps (Ye et al. 2024).

<p class="caption">Liu et al., "RegMix", ICLR 2025, arXiv 2407.01492; Ye et al. 2024, "Data Mixing Laws", arXiv 2403.16952, Section 4.2. Toy version with two sources: a pretend loss stands in for training. Plot: figures/07_regmix_toy.py.</p>

Note: RegMix: draw 512 random mixtures, train one 1M-parameter model on each (1B tokens), fit a regression mixture → loss, ask it for the best of many new mixtures, train the real model once on that. Numbers from the abstract: the predicted mixture for a 1B model on 25B tokens beats all 64 alternative 1B models; matches or beats DoReMi "using just 10% of the computational resources". Their LightGBM regressor reaches 97.12% Spearman rank correlation between predicted and true loss ranks for 1M models (Table 2). Target is validation loss on Pile-CC. Finding worth saying aloud: web corpora correlate more with downstream performance than the "high quality" sources. In the toy, a hidden quadratic plus noise stands in for "train a 1M model and measure its loss", which is the expensive part; np.polyfit fits the curve. RegMix uses LightGBM instead of a quadratic, many sources instead of two, and 512 runs instead of 16. Deep version: the paper's Section 3.

---

<p class="kicker">Learned mixtures · 7</p>

## Stratified sampling is a baseline learned mixtures rarely beat.

- **Stratified** sampling gives every source the same weight.
- **Aioli** (2024) finds that no existing method consistently beats stratified sampling on average test perplexity, the loss the model puts on text it did not train on.
- **Held et al.** (2025) find that token-count heuristics are strong baselines.
- So run a stratified or token-count mix first, and make the learned mix beat it at the target scale.

<p class="caption">Chen et al., "Aioli", arXiv 2411.05735; Held et al. 2025, arXiv 2501.11747.</p>

Note: Aioli abstract: "no existing method consistently outperforms a simple stratified sampling baseline in terms of average test perplexity". Their reason: existing methods "set their mixing law parameters inaccurately". Aioli itself estimates the parameters during training and beats stratified by 0.27 perplexity points on average. Held et al.'s heuristics are UniMax-style: weights from token counts, with a cap on repeats. My data curation note calls Aioli "the corrective to DoReMi hype". Marin Datakit (Sept 2026) checks its learned mixture against a simple baseline up a scaling ladder for the same reason (from my note).

---

<p class="kicker">Learned mixtures · 8</p>

## Small runs pick the right dataset about 80% of the time.

- DataDecide trained 25 corpora at 14 sizes, from 4M to 1B parameters, each 3 times with different random seeds: **1,050 models**.
- Ranking corpora with one **150M** model predicts the **1B** ranking in about **80%** of the pairs of corpora compared.

<p class="caption">Magnusson et al. 2025, "DataDecide", arXiv 2504.11393.</p>

Note: Abstract: "the ranking of models at a single, small size (e.g., 150M parameters) is a strong baseline for predicting best models at our larger target scale (1B) (~80% of comparisons correct)". The abstract also says continuous likelihood metrics make "MMLU, ARC, HellaSwag, MBPP, and HumanEval >80% predictable at the target 1B scale with just 0.01% of the compute" (lecture 9 explains likelihood scoring). The 1,050-model count is from my note. The lesson for A1: your small ablations are informative, and wrong one time in five. Run the decisive one twice.

---

<!-- .slide: class="divider" data-background-image="assets/semaphore.jpg" data-background-size="cover" data-background-position="center" -->

<div class="band">
<p class="kicker">Part 3</p>

## Good data runs out, so we read what we have again.
</div>

Note: And then? Every mixture so far assumed enough clean text to read each source once. It does not run out evenly, and pressing harder on the filter makes it run out sooner. Repeating becomes part of the mixture.

---

<!-- .slide: class="statement" -->

<div>
<div class="num">40 ×</div>

# Guess: 100B tokens read 40 times are worth how many fresh tokens?

<p>Write a number down. We check it in four slides.</p>
</div>

Note: Take three guesses from the room. Most will say something between 100B and 4T. The answer (about 1.5T, from Muennighoff et al.'s fit) comes out of the code block four slides on. The next figure deliberately stops its labels at 16 epochs.

<img class="sticker br" src="stickers/manicule-right.png">

---

<p class="kicker">Repetition · 1</p>

## Four epochs are almost as good as fresh data.

![Effective data vs epochs](figures/07_repetition.png)

<p class="caption">Muennighoff et al. 2023, "Scaling Data-Constrained Language Models", arXiv 2305.16264, Eq. 5 with fitted R*<sub>D</sub> = 15.4. Plot: figures/07_repetition.py.</p>

Note: Explain the plot: x is how many times you read the same data; y is how much fresh data it is worth. Dashed line is what you would get if repeats were free, red is what they are worth. Abstract: "training with up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data. However, with more repetition, the value of adding compute eventually decays to zero." 400 training runs, up to 9B parameters and 900B tokens.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Repetition · 2</p>

## Each repeat is worth a little less than the one before.

<div data-id="repeat">

$$ D' = U + U \cdot R $$

</div>

<p class="inwords">In words: if repeats were free, 100B unique tokens (U) read 4 times, so 3 repeats (R), would be worth 100 + 300 = 400B tokens.</p>

Note: $U$ is the number of unique tokens, $R$ the number of repeats after the first pass (epochs minus one), $D'$ the effective number of fresh tokens it is worth. This is the dashed line on the plot.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Repetition · 2</p>

## Each repeat is worth a little less than the one before.

<div data-id="repeat">

$$ D' = U + U \cdot R^* \left(1 - e^{-R/R^*}\right) $$

</div>

<p class="inwords">In words: with R* = 15.4, fitted to their 400 runs, 100B tokens read 4 times are worth about 373B fresh tokens; read 40 times, never more than 100 + 1,540B.</p>

Note: $R^*$ is a constant fitted to their 400 runs, 15.4 (Muennighoff et al. 2023, Eq. 5). For small $R$ the bracket is close to $R/R^*$, so the formula is the dashed line again; for large $R$ it flattens at $U \cdot R^*$ extra. After about 16 epochs a repeated token is worth 1/e, about 37%, of a fresh one.

---

<p class="kicker">Repetition · 3</p>

## Forty passes over 100B tokens are worth about 1,500B fresh ones.

```python run
import math
U, R_star = 100, 15.4                  # 100B unique tokens; fitted constant
for epochs in [1, 2, 4, 16, 40]:
    R = epochs - 1                     # repeats after the first pass
    worth = U + U * R_star * (1 - math.exp(-R / R_star))
    print(f"{epochs:3d} epochs: {epochs*U:5d}B read, worth {worth:5.0f}B fresh")
```

Check your guess.

Note: Output: 4 epochs about 373B of 400B read; 16 epochs about 1,059B of 1,600B; 40 epochs about 1,518B of 4,000B. Most of the compute of the last 24 epochs is wasted.

---

<p class="kicker">Repetition · 4</p>

## Keep a tenth of the web and you read it ten times.

- FineWeb-Edu and DCLM keep roughly a tenth, and the token budget does not shrink with them.
- So a long run reads the surviving tenth about ten times, and each pass is worth less than the one before.
- Nemotron-CC keeps more unique text: it uses every quality tier instead of the top one, and ends with **4x** more unique real tokens than DCLM.

<p class="caption">Su et al. 2024, "Nemotron-CC", arXiv 2412.02595 (ACL 2025).</p>

Note: Abstract numbers: +5.6 MMLU over DCLM for the high-quality subset at a 1T-token horizon; the full 6.3T set (4.4T real, 1.9T synthetic, split from my note) matches DCLM on MMLU with four times more unique real tokens; at 15T the 8B beats Llama 3.1 8B by +5 MMLU, +3.1 ARC-Challenge, +0.5 average on ten tasks. Several classifiers vote to place pages in 20 bins, grouped into 5 tiers (from my note); relaxed heuristic filters for the top tiers. See also Mohri, Duchi and Hashimoto, "A Bitter Lesson for Data Filtering" (arXiv 2605.19407): "with enough compute, the best data filter is no data filter". Aggressive filtering wins at low compute; broad pools win once repetition dominates.

---

<!-- .slide: class="divider" data-background-image="assets/babbage.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 4</p>

## Mid-training is a data stage.
</div>

Note: And then? Repeating was about how often. The last lever is order: which mixture you read first, and which you read at the end while the learning rate falls to zero.

---

<p class="kicker">Mid-training · 1</p>

## Llama 3 ends pretraining by annealing on its best data.

![Learning rate with the annealing phase shaded](figures/07_anneal.png)

Llama 3 calls the last stretch annealing. Lecture 5 called the same falling learning rate the cooldown. From here on it is annealing.

<p class="caption">Llama Team 2024, arXiv 2407.21783, Sections 3.1.3 and 3.4.3. Schematic; the anneal is drawn wider than its share. Plot: figures/07_anneal.py.</p>

Note: Quotes: "During pre-training on the final 40M tokens, we linearly annealed the learning rate to 0, maintaining a context length of 128K tokens. During this annealing phase, we also adjusted the data mix to upsample data sources of very high quality." The result, if asked: "annealing improved the performance of a pre-trained Llama 3 8B model on the GSM8k and MATH validation sets by 24.0% and 6.4%, respectively. However, the improvements on the 405B model are negligible". GSM8k and MATH are maths word-problem benchmarks (lecture 9); the paper does not say whether 24.0% is points or relative. Checkpoints are averaged during the anneal to give the released base model. They exclude benchmark training sets from the annealing data. The decay phase is when the model is most sensitive to what it reads.

---

<p class="kicker">Mid-training · 2</p>

## Modern pretraining is three or four stages, each with its own mix.

![Pretraining stages of three models](figures/07_stages.png)

<p class="caption">Raschka, "New LLM Pre-training and Post-training Paradigms", 2024 (Llama 3.1; AFM is the Apple Foundation Model, server); Wolfe, "Olmo 3 and the Open LLM Renaissance"; Ai2 Olmo 3 release. Plot: figures/07_stages.py.</p>

Note: Explain the plot: one bar per model, bar length proportional to tokens, one colour per stage; the thin stages are labelled on the right. Every stage is a new data mixture with its own weights. Llama 3.1: 15.6T at 8K context, 800B long context to 128K, 40M anneal. AFM: 6.3T core, 1T continued with maths and code up, 100B to 32K context. Olmo 3: Wolfe's post (Dolma 3 Mix ~6T tokens from a 9T pool; Longmino 100B from a 600B pool, context 8K to ~65K, long:short mixed 34:66) and my note (Dolma 3 Mix 5.9T). Qwen 2 in Raschka's post: 7T tokens then a long-context stage from 4,096 to 32,768.

---

<p class="kicker">Mid-training · 3</p>

## A short anneal is a cheap test of a new source.

Llama 3 annealed its 50% checkpoint over **40B** tokens with **30%** candidate data, and compared it with the same anneal without the candidate.

> Using annealing to evaluate new data sources is more efficient than performing scaling law experiments for every small dataset.
> <cite>Llama Team 2024, Section 3.1.3</cite>

Note: Candidate mix 30% candidate, 70% default. This is the version you can afford on A1: take your trained checkpoint, decay on a mix with the candidate, compare loss on text you did not train on. Olmo 3 did the same at scale, from Wolfe's post: many "microanneals" in parallel to build Dolmino, 100B tokens from a 2.2T pool (pool size from my note) of maths, code, QA, instruction and reasoning data and filtered web; then five rounds of "integration tests" (the full candidate mix, annealed and post-trained); the released mid-trained model is "a merge of two independently-trained models with different seeds". Post-training data types in the mid-training mix are "consistently beneficial". Wolfe, "Notes on Midtraining", defines it as "an intermediate stage between general pretraining and post-training that continues the pretraining process on a more curated data distribution, often by annealing the data mixture toward higher-quality, domain-specific, reasoning, or instruction-like data." TODO: the practical examples in "Notes on Midtraining" are behind the paywall; only the free preview was read.

---
<!-- .slide: class="divider" data-background-image="assets/press.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 5</p>

## Score every page, then weight every bucket.
</div>

Note: And then? Lecture 6 stopped at a score on every page. A score is not yet a decision: the decision is how often to read each bucket of pages.
---

<p class="kicker">Score, don't filter · 1</p>

## RedPajama-v2 shipped the signals and left the decision open.

- **RedPajama-v2** (2023) ships over **100T** raw tokens with 40+ quality signals per document, and applies no filter.
- The next two slides show what a pipeline does once every page carries a number.

<p class="caption">Lineage and numbers from my data curation note; Nemotron-CC: Su et al. 2024, arXiv 2412.02595.</p>

Note: My phrase for RedPajama-v2: "Ship signals, not decisions. The root of the score-don't-filter school." Lecture 6 showed why deleting is irreversible; this part shows what you can do instead once the score exists. The two slides that follow are the closure of the whole lecture: the quality score from lecture 6, the learned mixture from part 2, and the repetition from part 3, in one pipeline.

---
<p class="kicker">Score, don't filter · 2</p>

## Datakit turns 25 trillion tokens into 200 buckets you can weight.

| step | what it does | tokens left |
|---|---|---|
| collect | 152 open datasets, 18.71B documents | 25.25T |
| dedup | exact, then MinHash over 5-grams, within and across sources | 23.12T |
| decontaminate | drop pages matching 13-word n-grams of the test sets | 23.11T |
| bucket | 40 topics by 5 quality bands | 23.11T in 200 buckets |

A page is not deleted for scoring low. It is placed in a bucket, and the bucket gets a weight.

<p class="caption">Held 2026, "Curating 25 Trillion Tokens for LLM Pre-Training", Marin and Open Athena, 11 September 2026.</p>

Note: Every number is the blog's. Dedup "removed 2.33 billion documents (12.5% of the raw data pool) and 2.13 trillion tokens, or 8.4%"; decontamination with exact 13-gram matching and a 50% paragraph threshold removes "another 13.66 billion tokens"; the pool then holds 23.11 trillion available tokens. Topics: spherical k-means to 5,000 regions, merged into 40 topics each holding at least 1% of the data. Bands: a FineWeb-Edu-style scorer, five bands, thresholds calibrated by content type, and the blog's own words are "we use these scores to group data rather than filter it". Watch the units on the dedup row: 12.5% of the documents is 8.4% of the tokens, so do not subtract the percentage from 25.25T.

---

<p class="kicker">Score, don't filter · 3</p>

## A thousand proxy runs pick the weights, and the gain is untested.

- Each proxy is a small model trained on a random mixture of the 200 buckets, budgeted to repeat each bucket as often as the full run would.
- A regression from bucket weights to score is fitted over 872 released runs, from just over 1,000 in total.
- The blog compares the winning mixture with proportional sampling up a ladder of larger models, and publishes no result of that comparison yet.

<p class="caption">Held 2026, Marin Datakit. The recipe follows RegMix, and the blog writes that whether the fitted response transfers to larger models "remains to be tested".</p>

TODO: my own take on Datakit.

Note: Say the limit out loud: this is the newest pipeline in the deck and the only one whose mixture has no published gain. What it does publish is the whole pipeline, the registry and 872 proxy runs, which is more than the closed labs give.
---

<!-- .slide: class="statement" -->

<div>
<div class="num">2 runs</div>

# Now you: change the mixture, keep the held-out stories.

<p>Same token budget, two corpora. Compare held-out bits per byte.</p>
</div>

Note: 25 minutes, pairs. The second source can be the pages you cleaned in lecture 6. Each run is 3 minutes on a laptop CPU with the default config. Both runs report n=1; say so next to every number. TODO: decide whether this is a class exercise or part of A1.

<img class="sticker br" src="stickers/manicule-right.png">

---

<p class="kicker">Lab</p>

## Your model now trains on a mixture you chose.

<img class="sticker tr sm" src="stickers/wrench.png">

```python
documents = read_documents()
n_val = len(documents) // 10                     # the last 10% of stories are held out
splits = {"train": documents[:-n_val], "val": documents[-n_val:]}
for split, docs in splits.items():
    ids = encode_documents(docs, merges)
    ids.tofile(f"data/{split}.bin")
```

<pre class="output fragment">train: 1133 documents, 239,791 tokens, 890,183 bytes, 3.71 bytes per token
val: 125 documents, 23,934 tokens, 89,916 bytes, 3.76 bytes per token</pre>

The mixture is whatever sits in the first 1,133 documents of `data/tiny.txt`.

Note: From code/data.py (the `__main__` block, using `read_documents` and `encode_documents`). The output is the README's real run on TinyStories. There is no mixture switch in the code: you change the mixture by changing the file. The commands, from code/:

    python data.py && python train.py --out runs/tiny
    cp data/tiny.txt data/tiny_original.txt
    # edit data/tiny.txt: replace some of the first 1,133 stories with your own documents,
    # separated by <|endoftext|>; keep 1,258 documents in total and the last 125 unchanged
    python data.py && python train.py --out runs/mix
    python eval.py runs/tiny/ckpt.pt runs/mix/ckpt.pt

Keep the document count at 1,258, or n_val changes and the held-out set with it. Do not rerun tokenizer.py, so both runs share a tokenizer and val.bin is byte-for-byte the same. train.py prints the epochs of the training set: that is part 1's epoch count for your mix. Both runs are n=1. The eval line to compare is "held-out bits per byte".

---

<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Next week · 10 Dec · room SR 15.05</p>

# Inference

<p class="tagline">A1 leaderboard results, then why decoding waits on memory.</p>
<p class="kicker">A1 due before class · Note the room change: SR 15.05 · Thursday 15:15</p>
</div>
<div class="pic" style="background-image:url(assets/luyken.jpg)"></div>

---

<p class="kicker">Reading</p>

## Reading for this week.

<img class="sticker br sm" src="stickers/owl.png">

- Read Section 4 of Penedo et al. 2024, [The FineWeb Datasets](https://arxiv.org/abs/2406.17557), on FineWeb-Edu.
- Read Sections 2–3 of Xie et al. 2023, [DoReMi](https://arxiv.org/abs/2305.10429).
- Read Section 4 of Ye et al. 2024, [Data Mixing Laws](https://arxiv.org/abs/2403.16952), on predicting a mixture's loss before training it.
- Read Sections 1–4 of Muennighoff et al. 2023, [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264).
- Read Graliński and So 2024, [Recipe for Success: Blending Data for Better LLM Pretraining](https://www.snowflake.com/en/blog/engineering/blending-data-for-better-llm-pretraining/), on Snowflake's blog.
- Read the Dolma 3 and mid-training sections of Wolfe, [Olmo 3 and the Open LLM Renaissance](https://cameronrwolfe.substack.com/p/olmo-3).
- If you want more, read Magnusson et al. 2025, [DataDecide](https://arxiv.org/abs/2504.11393).

Note: If they read one thing: FineWeb Section 4, it is eight pages and every number in it is ablated.
