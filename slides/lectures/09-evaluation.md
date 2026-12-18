<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Advanced Machine Learning · Lecture 9 · 17 Dec</p>

# Evaluation

<p class="tagline">Perplexity, benchmarks and judges measure different things. Every score carries its n, its seeds and its interval.</p>
<p class="kicker">Jana Lasser · Ruggero Marino Lazzaroni · Lorenz Prattes<br>Uni Graz · Winter 2026/27 · DAT.C3111UB</p>
</div>
<div class="pic" style="background-image:url(assets/diderot.jpg)"></div>

---

<p class="kicker">Where we are · 1</p>

## An evaluation turns something you care about into one number.

<div class="grid-example">
held-out bits per byte <span class="hi">1.14</span><br>
multiple choice, by likelihood <span class="hi">0.625</span><br>
multiple choice, by generation <span class="hi">0.217</span>
</div>

Same model, three numbers. What you mean by good is the **construct**; what you count is the **metric**.

Note: Real numbers from code/README.md: seed 0 held-out bits per byte 1.1413; means over three seeds on 40 three-option items, chance 0.333. Likelihood scores above chance; generation scores below chance. Ask: is this model good? By the end of today you can compute all three and say why they disagree. CS336 lecture 12 (what_is_good): "Core challenge: abstract construct to concrete metric."

---

<p class="kicker">Where we are · 2</p>

## The three instruments answer three different questions.

| instrument | question it answers | needs | typical failure |
|---|---|---|---|
| perplexity | how likely is this text under the model | probabilities, unseen text | depends on the tokenizer |
| benchmark | how often is the model right on fixed items | items with answers | leaked into training, too easy |
| LLM judge | which answer would a reader prefer | a judge model, a rubric | order, length, self-preference |

Note: Raschka's "4 main approaches" (magazine.sebastianraschka.com/p/llm-evaluation-4-approaches) adds verifiers (checkable maths/code answers) and leaderboards (human preference). Same map with more columns. Then we look at what each instrument is applied to.

---

<p class="kicker">Where we are · 3</p>

## Four kinds of evaluation, from frozen weights to teams of agents.

| kind of model | what is scored | one example |
|---|---|---|
| base pretrained | next-token likelihood on text | A1 bits per byte on held-out text |
| chat / instruct | answers to instructions | IFEval, MT-Bench |
| agentic | actions over steps in an environment | SWE-bench (fix a real repo, tests decide) |
| multi-agentic | several agents coordinating or competing | MultiAgentBench |

Note: The line is a gradient, not a strict taxonomy: an instruct model can be run as an agent, and an agent benchmark uses a base or instruct model underneath. But the evaluation harness and the failure mode change from row to row. IFEval (Zhou et al. 2023, arXiv:2311.07911) checks verifiable instructions ("write at least 400 words, no commas"); MT-Bench is a two-turn judge-scored conversation (Zheng et al. 2023, arXiv:2306.05685); SWE-bench (Jimenez et al. 2023, arXiv:2310.06770) checks whether the produced patch passes the project's tests; MultiAgentBench (Zhu et al. 2025, arXiv:2503.01935) scores collaboration and competition across scenarios.

---

<p class="kicker">Where we are · 4</p>

## Moving down the list adds generation steps, and with them run-to-run noise.

<div class="grid-example">
base pretrained <span class="hi">→</span> chat / instruct <span class="hi">→</span> agentic <span class="hi">→</span> multi-agentic<br>
no generation &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; one answer &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; tool loop &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; many agents, many turns<br>
deterministic &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; some sampling &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; many stochastic steps &nbsp;&nbsp; most stochastic
</div>

A base model's held-out bits per byte is the same every time you evaluate it. An agent's score can change from one attempt to the next.

Note: This is why agentic and multi-agentic scores are often reported with pass@k, repeated attempts or confidence intervals, while perplexity is one number on fixed text. The base-model score is deterministic for fixed weights and text; the model output still varies if the base model is sampled, but the usual base benchmarks score log-likelihood, not generated text.

---

<!-- .slide: class="divider" data-background-image="assets/press.jpg" data-background-size="cover" data-background-position="center" -->

<div class="band">
<p class="kicker">Part 1</p>

## Perplexity measures surprise on unseen text.
</div>

---

<p class="kicker">Perplexity · 1</p>

## Held-out text is text the model never trained on.

<div class="cols">
<div>

**Training text**

A model can memorise it. A lookup table would score perfectly and be useless.

</div>
<div>

**Held-out text**

Kept aside before training, same kind of text. The score here is the one that counts.

</div>
</div>

Note: Same idea as a test set in any ML course. For LLMs "never saw" is harder than it sounds, because training data is scraped from the same web as many test sets. That is the contamination slide in Part 2.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Perplexity · 2</p>

## Perplexity is how many tokens the model is torn between, on average.

<div class="grid-example" data-id="ppl" style="min-height: 7em">
Graz → <span class="hi">is</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;p = 1/4<br>
Graz is → <span class="hi">in</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;p = 1/2<br>
Graz is in → <span class="hi">Austria</span>&nbsp;&nbsp;p = 1/8
</div>

Note: The model's probability for each actual next token of the held-out sentence "Graz is in Austria". Made-up round numbers so the arithmetic works by hand.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Perplexity · 2</p>

## Perplexity is how many tokens the model is torn between, on average.

<div class="grid-example" data-id="ppl" style="min-height: 7em">
Graz → <span class="hi">is</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;p = 1/4 &nbsp;&nbsp;−ln p = 1.39<br>
Graz is → <span class="hi">in</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;p = 1/2 &nbsp;&nbsp;−ln p = 0.69<br>
Graz is in → <span class="hi">Austria</span>&nbsp;&nbsp;p = 1/8 &nbsp;&nbsp;−ln p = 2.08<br>
average: loss L = 1.39 nats per token
</div>

A **nat** is the unit you get when the log is the natural log, ln.

Note: −ln p is the loss per token from lecture 5: 0 when the model was sure and right, large when it gave the right token little probability.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Perplexity · 2</p>

## Perplexity is how many tokens the model is torn between, on average.

<div class="grid-example" data-id="ppl" style="min-height: 7em">
Graz → <span class="hi">is</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;p = 1/4 &nbsp;&nbsp;−ln p = 1.39<br>
Graz is → <span class="hi">in</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;p = 1/2 &nbsp;&nbsp;−ln p = 0.69<br>
Graz is in → <span class="hi">Austria</span>&nbsp;&nbsp;p = 1/8 &nbsp;&nbsp;−ln p = 2.08<br>
average: loss L = 1.39 nats per token
</div>

$$ \text{PPL} = e^{L} = \exp\Big(-\frac{1}{N} \sum_{i=1}^{N} \ln p(x_i \mid x_{<i})\Big) $$

<p class="inwords">In words: e to the 1.39 is 4.0. On this sentence the model was as unsure as a fair choice among 4 tokens.</p>

Note: PPL is perplexity. N is the number of predicted tokens (3 here), x_i the i-th token, x_<i everything before it. Check: 4 is the geometric mean of 4, 2 and 8.

---

<p class="kicker">Perplexity · 3</p>

## Perplexity takes four lines of Python.

```python run
import math
probs = [1/4, 1/2, 1/8]                  # model's p for each true next token
loss = sum(-math.log(p) for p in probs) / len(probs)
print(f"loss {loss:.2f} nats/token, perplexity {math.exp(loss):.1f}")
```

Change the last probability to 1/2 and run it again.

Note: With 1/4, 1/2, 1/2 the perplexity drops to about 2.5. Your A1 training loop already computes the loss; perplexity is one exp on top.

---

<p class="kicker">Perplexity · 4</p>

## The same sentence, cut into more tokens, gets a better perplexity.

<div class="grid-example">
tokenizer A: &nbsp;<span class="hi">Graz</span>|<span class="hi">&nbsp;is</span>|<span class="hi">&nbsp;in</span>|<span class="hi">&nbsp;Austria</span> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;4 tokens<br>
tokenizer B: &nbsp;<span class="hi">Gr</span>|<span class="hi">az</span>|<span class="hi">&nbsp;is</span>|<span class="hi">&nbsp;in</span>|<span class="hi">&nbsp;Aust</span>|<span class="hi">ria</span> &nbsp;&nbsp;6 tokens
</div>

- Say both models spend a total of 5.5 nats on the sentence.
- A spends 5.5 / 4 per token, perplexity **3.96**. B spends 5.5 / 6 per token, perplexity **2.50**.
- The text and the total surprise are the same. B only looks better.

Note: Made-up numbers; the arithmetic is real: exp(1.375) = 3.96, exp(0.917) = 2.50. Lecture 2 showed that a tokenizer is a compression scheme; this is the bill for it. Two A1 models with different tokenizers: their per-token perplexities are not comparable. That is why the A1 leaderboard ranks by bits per byte, a decision recorded in PLAN.md on 26 Sep.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Perplexity · 5</p>

## Bits per byte divides the loss by something no tokenizer can change.

<div data-id="bpb">

$$ \text{loss per byte} = \frac{N_\text{tokens}}{N_\text{bytes}} \cdot L $$

</div>

<p class="inwords">In words: 3.3 nats per token, and each token covers 4 bytes of text, so 3.3 / 4 = 0.83 nats per byte.</p>

Note: N_tokens and N_bytes are counted on the held-out text itself; L is the loss per token. Bytes of UTF-8 text are the same whatever the tokenizer did to them.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Perplexity · 5</p>

## Bits per byte divides the loss by something no tokenizer can change.

<div data-id="bpb">

$$ \text{BPB} = \frac{N_\text{tokens}}{N_\text{bytes}} \cdot \frac{L}{\ln 2} $$

</div>

<p class="inwords">In words: BPB is bits per byte. Dividing by ln 2 = 0.693 turns nats into bits, so 0.83 / 0.693 = 1.19 bits per byte.</p>

Note: Bits because it reads as compression: a BPB of 1.19 means the model could store this text in 1.19 bits per byte, where plain UTF-8 uses 8.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Perplexity · 5</p>

## Bits per byte divides the loss by something no tokenizer can change.

<div data-id="bpb">

$$ \text{BPB} = \frac{N_\text{tokens}}{N_\text{bytes}} \cdot \frac{L}{\ln 2} $$

</div>

| model | nats/token | bytes/token | bits per byte |
|---|---|---|---|
| A: big vocabulary | 3.3 | 4.0 | **1.19** |
| B: small vocabulary | 3.0 | 3.0 | **1.44** |

A has the higher loss per token and the better model per byte.

Note: The numbers are illustrative; the arithmetic is real: 3.3 / (4.0 × 0.693) = 1.19 and 3.0 / (3.0 × 0.693) = 1.44. Llama 3's tokenizer moves English from 3.17 to 3.94 characters per token compared with Llama 2's (Llama 3 paper, Section 3.2), which alone shifts per-token perplexity.

---

<p class="kicker">Perplexity · 6</p>

## Bits per byte is the held-out loss summed, divided by the held-out bytes.

```python
n_bytes = [len(b) for b in tokenizer.token_bytes(merges, [])] + [0] * len(specials)
total_nats, total_bytes, total_tokens = 0.0, 0, 0
T = model.block_size
for start in range(0, len(ids) - 1, T):
    window = torch.from_numpy(ids[start:start + T + 1].astype(np.int64))[None]
    total_nats -= model.logprob(window).sum().item()
    total_bytes += sum(n_bytes[i] for i in window[0, 1:].tolist())
    total_tokens += window.size(1) - 1
return total_nats / total_bytes / math.log(2), math.exp(total_nats / total_tokens)
```

<pre class="output fragment">runs/example/ckpt.pt: held-out bits per byte 1.1413, perplexity 19.53 per token</pre>

Note: `bits_per_byte` in code/eval.py, without its def line. `model.logprob` gives log p of every actual next token. Every held-out token is predicted once, in windows of the context length T. n_bytes[i] is how many bytes token i stands for; special tokens count 0. The output is the README's real run. 19.53 per token and 1.14 per byte are the same model; only the second is comparable across tokenizers.

---

<p class="kicker">Perplexity · 7</p>

## Perplexity tracks pretraining well and says little about following instructions.

- Loss falls smoothly with compute, which is why scaling laws are fitted on it (lecture 5).
- It scores every token, including ones nobody cares about ("Stanford was founded in 1885").
- It is right for "is this pretraining run better" and wrong for "does this chat model follow instructions".

<p class="caption">CS336 lecture 12, perplexity.</p>

Note: Some benchmarks are perplexity comparisons: LAMBADA (predict the last word) and HellaSwag (pick the likeliest ending). Conditional perplexity scores only the answer: p(response | prompt)^(1/|response|). DataDecide (lecture 7) found that likelihood metrics make small-scale data decisions predictable at 0.01% of the compute. CS336 L12 also warns about perplexity leaderboards: you must trust that the submitted probabilities sum to one.

---

<p class="kicker">Benchmarks · 1</p>

## An MMLU item is a question, four options and one letter.

> The tendency for migration to decrease with distance is called
>
> A. push factors. &nbsp; B. pull factors. &nbsp; **C. distance decay.** &nbsp; D. migration selectivity.

<p class="caption">MMLU, high_school_geography, test split (cais/mmlu on the Hugging Face Hub). Hendrycks et al. 2021.</p>

MMLU has 57 subjects and 14,042 test items.

Note: Hendrycks et al. 2021, arXiv:2009.03300. Item fetched from the Hugging Face datasets server, answer index 2 = C. CS336 L12: "Despite the name, MMLU is really about testing knowledge, not language understanding"; questions were collected by graduate and undergraduate students from freely available sources. The next slides score this exact item in several ways.

---

<p class="kicker">Benchmarks · 2</p>

## The log-likelihood of an answer is the sum of its tokens' log-probabilities.

$$ \log p(\text{answer} \mid \text{prompt}) = \sum_{t} \log p(a_t \mid \text{prompt}, a_{<t}) $$

<p class="inwords">In words: add the model's log probability for each token of the option, after the question and options are fed in as the prompt.</p>

Feed prompt and option in together and read off the probability of each answer token. Pick the option with the highest log-likelihood. No generated text is needed.

Note: a_t is the t-th token of the answer, a_<t the answer tokens before it. The higher (closer to 0), the more the model expects this answer. Scoring choices: the letter only (" A"), the answer text summed, or the answer text per token. They can disagree, next slide.

---

<p class="kicker">Benchmarks · 3</p>

## Scored by letter, the model answers A; scored by text, per token, C.

```python run
letter = {"A": -1.1, "B": -2.3, "C": -1.4, "D": -2.0}   # log p(" A" | prompt)
text = {"A": [-2.0, -1.5], "B": [-2.6, -1.4],           # log p per option token
        "C": [-3.1, -0.6, -0.2], "D": [-2.2, -3.0, -1.8]}
summed = {k: sum(v) for k, v in text.items()}
per_token = {k: sum(v) / len(v) for k, v in text.items()}
for rule, scores in [("letter", letter), ("text, summed", summed), ("text, per token", per_token)]:
    print(f"{rule:16s} {max(scores, key=scores.get)}")
```

The model and the item are the same. The scoring rule picks the answer.

Note: These are worked log-probabilities for the item on the previous slide, chosen so the three rules disagree the way they often do. Wolfe, "The Anatomy of an LLM Benchmark" (cameronrwolfe.substack.com/p/llm-bench); Miller 2024, arXiv:2411.00640. Output: letter A, text summed A, text per token C. Long options lose when summed, because every extra token adds log-probability. lm-eval-harness calls the per-token version acc_norm (the unit varies by harness). Wolfe's statistics post (after Miller 2024): token probabilities remove within-question sampling variance. Always report the scoring rule.

---

<p class="kicker">Benchmarks · 4</p>

## Generative scoring asks the model to write, then parses what it wrote.

```python run
import re
answer = "C"
for out in [" C. distance decay", " The answer is C", " distance decay", " A or C"]:
    match = re.search(r"\b([ABCD])\b", out)          # first standalone letter
    pred = match.group(1) if match else None          # None counts as wrong
    print(f"{out!r:22} -> {pred}   {'right' if pred == answer else 'wrong'}")
```

The model that wrote "distance decay" knew the answer and scores 0.

Note: Raschka's evaluation post implements this version (extract the first A/B/C/D letter). Wolfe, "The Anatomy of an LLM Benchmark"; Miller 2024, arXiv:2411.00640. The score now includes the format; small base models fail here long before they fail the log-likelihood version. Wolfe, "The Anatomy of an LLM Benchmark": converting multiple-choice to generative formats caused "as much as a 35% performance drop" in one study, and multiple choice "can artificially inflate performance due to random guessing". Always report which one you used.

---

<p class="kicker">Benchmarks · 5</p>

## Benchmarks saturate, so each generation gets a harder one.

| benchmark | what changed | reported |
|---|---|---|
| MMLU-Pro | 5,886 easy items removed, 4 to 10 options, chain of thought | models drop 16–33% vs MMLU |
| GPQA | 61 PhD writers, "Google-proof" | experts 65%, non-experts with Google 34%, GPT-4 39% |
| Humanity's Last Exam | expert-written, filtered against frontier models | leaderboard moves weekly; check the live page |

<p class="caption">CS336 lecture 12, exam_benchmarks. GPQA: Graduate-level Google-Proof Q&A. Chain of thought: the model writes its reasoning before the answer.</p>

Note: Saturated means the best models score near the top, so the benchmark no longer separates them. MMLU-Pro: Wang et al. 2024, arXiv:2406.01574; GPQA: Rein et al. 2023, arXiv:2311.12022; numbers from CS336 L12; Wolfe: BIG-Bench Hard was "saturated by early 2025". Humanity's Last Exam (arXiv:2501.14249) is the next step: expert-written questions filtered against frontier models; the leaderboard moves every week, check the live page rather than quoting a stored top score.

---

<p class="kicker">Benchmarks · 6</p>

## A model trained on the internet may have read the test.

- GSM1k: 1,205 new problems matching GSM8k.
- Accuracy drops **up to 8%**, and some model families overfit at almost every size.
- The drop is larger for models that reproduce GSM8k items word for word.

<p class="caption">Zhang et al. 2024, NeurIPS 2024 D&B, arXiv:2405.00332.</p>

Note: Zhang et al. 2024, arXiv:2405.00332. Section 3: "GSM1k consists of 1205 problems". Abstract: accuracy drops up to 8%; the paper reports a positive Spearman rank correlation of 0.36 (printed as r² = 0.36 in the abstract) between a model's likelihood of generating GSM8k and its GSM8k–GSM1k gap. Frontier models showed minimal overfitting. Remedies from CS336 L12: infer overlap from the model, report overlap, use fresh evals (LiveCodeBench), use private evals. From lecture 7: 13-gram decontamination of the training set. For A2: an eval you wrote this winter cannot be in anyone's pretraining data.

---

<p class="kicker">Benchmarks · 7</p>

## Practitioners open aggregate leaderboards to choose a model.

<div class="cols">
<div>

**Hugging Face Spaces**

- LMArena: blind pairwise votes, then a ranking
- MTEB: embedding models across 100+ tasks
- Artificial Analysis: composite index, price, speed

</div>
<div>

**What to read on them**

- The column you care about: accuracy, cost, latency, context
- Who sits at the top and who leads each size class
- The benchmark mix, not one number

</div>
</div>

Note: These are living pages, not fixed benchmarks: open huggingface.co/spaces/mteb/leaderboard for embeddings, lmarena.ai for preference votes, artificialanalysis.ai for the composite Intelligence Index and price/speed. MTEB (Muennighoff et al. 2022, arXiv:2210.07316): huggingface.co/spaces/mteb/leaderboard; English general tracks 41 tasks, multilingual 121. LMArena is a crowd preference signal, useful but not a controlled benchmark; Artificial Analysis aggregates several public benchmarks into one index and is closer to "which model would I actually deploy". Reading the mix matters more than the top row.

---

<!-- .slide: class="divider" data-background-image="assets/babbage.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 3</p>

## LLMs can judge LLMs, with known biases.
</div>

---

<p class="kicker">Judges · 1</p>

## A judge scores one answer (pointwise) or compares two (pairwise).

| | pointwise | pairwise |
|---|---|---|
| what it scores | one answer on its own | two answers head to head |
| needs | a rubric or checklist | a reference answer or another model |
| example | rubric grade for one essay | blind pair voted, ranked by Elo |

Rubrics suit pointwise grading. Reference comparisons or model-versus-model pairs, ranked with Elo, suit pairwise.

Note: Pointwise judges ask "is this answer good?" and need an explicit rubric or checklist so the score is reproducible and your labels can validate it. Pairwise judges ask "which of these two is better?"; they need either a reference answer (reference-guided grading) or a second model output. Pairwise model comparisons turn many blind pair votes into a ranking, usually with Elo or a Bradley-Terry model, as in Chatbot Arena. The two have different failure modes: pointwise rubrics drift with wording and length, pairwise judges have position bias, which the swap check on the next slides addresses.

---

<p class="kicker">Judges · 2</p>

## Pointwise: one answer, a rubric, one score.

<div class="grid-example">
prompt: "Explain in one sentence why the sky is blue."<br>
answer: "Sunlight scatters more from short wavelengths in air, so blue light reaches your eyes from all directions."<br>
rubric: 0 wrong · 1 partial · 2 correct and one sentence<br>
judge: <span class="hi">2</span>  reason: correct mechanism, one sentence
</div>

Pointwise asks "is this answer good?" The rubric fixes what the score means.

Note: The rubric must be written down before you run the judge: here 0 = wrong or unsupported, 1 = partial or two sentences, 2 = correct mechanism and one sentence. The judge returns the score and one line of reason; you can then validate the judge against your own labels on the same items. Ask the room: would a grader give 2 to a correct answer that runs to two sentences? The rubric says no, so the score is reproducible.

---

<p class="kicker">Judges · 3</p>

## Pairwise: two answers, a reference or another model, one vote.

<div class="grid-example">
prompt: "Name two causes of the French Revolution."<br>
reference: "War debts; bread prices."<br>
A: "The state faced war debt and rising bread prices."<br>
B: "War debts; bread prices; the state owed a great deal; bread was expensive."<br>
blind vote: <span class="hi">A</span>, then swap the order; repeat to build an Elo ranking
</div>

Pairwise asks "which of these two is better?" It compares against a reference or another model.

Note: Reference-guided pairwise asks which answer is closer to the reference; model-versus-model pairwise shows only A and B (no reference) and asks which is better. In both cases the judge sees the prompt and the two answers. Swap A and B: if the winner changes, call it a tie, otherwise count the win. Feed many such pairs into Elo or Bradley-Terry to rank models, as Chatbot Arena does. Here B is the padded answer from the verbosity-bias slide; a judge that picks B is preferring length over content.

---

<p class="kicker">Judges · 4</p>

## A strong LLM judge agrees with humans as often as humans agree.

Open-ended answers have no letter to match, so you ask a strong model to compare or grade them.

GPT-4 as judge agrees with human preferences **over 80%** of the time, the level at which humans agree with each other.

<p class="caption">Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", NeurIPS 2023 D&B, arXiv 2306.05685.</p>

Note: Abstract: "strong LLM judges like GPT-4 can match both controlled and crowdsourced human preferences well, achieving over 80% agreement, the same level of agreement between humans". MT-Bench has 80 multi-turn questions; Chatbot Arena collects crowd votes on anonymous pairs. Judges are cheap to run. Their biases are known: position, verbosity, self-enhancement, plus limited reasoning when grading maths.

---

<p class="kicker">Judges · 5</p>

## Swap the two answers and most 2023 judges changed their verdict.

<img class="sticker tr sm" src="stickers/scales.png">

![Position bias of three LLM judges](figures/09_position_bias.png)

<p class="caption">Zheng et al. 2023, Table 2, default prompt.</p>

Note: One bar per judge, split into consistent (same verdict both orders), prefers first, prefers second. Setup: two similar answers from GPT-3.5 (temperature 0.7) to each MT-Bench first-turn question; ask the judge, then swap the order. GPT-4 is consistent 65% of the time and prefers the first position in 30%; Claude-v1 prefers the first position 75% of the time. Fix: judge both orders and count a win only if it survives the swap, otherwise call it a tie.

---

<p class="kicker">Judges · 6</p>

## In the 2023 judge study, GPT-3.5 and Claude-v1 preferred the padded answer 91% of the time.

![Share of pairs where each judge preferred the padded answer](figures/09_length_bias.png)

<p class="caption">Zheng et al. 2023, Table 3, "repetitive list" attack on 23 answers.</p>

Note: One bar per judge, the share of the 23 pairs where it preferred the padded answer (answer 2 repeats the same three causes plus two restatements). GPT-4 fell for it 8.7% of the time. Two more biases from the same paper: self-preference, "GPT-4 favors itself with a 10% higher win rate; Claude-v1 favors itself with a 25% higher win rate", with the authors' caveat that a controlled study is hard; maths grading, 10 questions in both orders, 14 of 20 verdicts wrong with the default prompt, 6 of 20 with chain of thought, 3 of 20 with a reference answer (Section 3.3). The length bias got AlpacaEval gamed; Length-Controlled AlpacaEval (Dubois et al. 2024, arXiv:2404.04475) added a regression-based length control.

---

<p class="kicker">Judges · 7</p>

## Mitigations turn one judge call into a small evaluation.

| bias | mitigation |
|---|---|
| position | judge both orders; a win must survive the swap |
| one noisy verdict | ask k times and take the majority (self-consistency) |
| one judge's taste | panel of diverse judges, report agreement between them |
| length and style | length control, rubric checklist, reference-guided grading |
| no ground truth | pairwise model-vs-model comparison, many blind pairs (Arena) |

Note: Self-consistency (Wang et al. 2022, arXiv:2203.11171) is asking the same judge several times (sampling or orderings) and taking the majority or mean; it cuts variance and single-call flukes. A panel uses different judge families (e.g. GPT, Claude, Gemini) so one family's self-preference does not decide; report how often the panel disagrees. Reference-guided grading gives the judge the correct answer when one exists; cheapest fix for maths and code. Pairwise comparison against another model, as in Chatbot Arena (Chiang et al. 2024, arXiv:2403.04132), is useful for comparing models but needs many votes and a length/position-aware model. It is not very scientific: prompt distribution is self-selected; treat it as a preference leaderboard, not a benchmark.

---

<p class="kicker">Judges · 8</p>

## Validate a judge against your own labels before you trust its numbers.

- Label **50** items yourself, blind to which model wrote them.
- Run the judge on the same 50, in both orders.
- Report its agreement with you, with a CI, which is about ±14 points on 50 items.
- Feed it a wrong answer and a padded one, and check it catches both.
- Never let the model you are evaluating be its own judge.

Note: The ±14 is 1.96 × sqrt(0.5 × 0.5 / 50) ≈ 0.139, the worst case, from the CI formula in Part 4. My rule applies: a checker must be shown failing on a case it should catch before anyone relies on it. A rubric or checklist improves reliability for humans and judges alike (CS336). Agreement above chance on 50 items still has a ±14 point interval; a judge you have not validated is a guess.

---

<!-- .slide: class="divider" data-background-image="assets/semaphore.jpg" data-background-size="cover" data-background-position="center" -->

<div class="band">
<p class="kicker">Part 4</p>

## Every score comes with noise.
</div>

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Variance · 1</p>

## Resample the benchmark and the score moves.

<div class="grid-example" data-id="boot" style="min-height: 5em">
20 items:&nbsp;&nbsp;&nbsp;&nbsp;1 1 0 1 1 1 0 1 0 1 1 0 1 1 1 0 1 0 1 1 &nbsp;&nbsp;→ <span class="hi">0.70</span><br>
resample 1:&nbsp;&nbsp;0 1 1 1 0 1 1 1 1 1 1 1 1 1 1 1 1 1 0 1 &nbsp;&nbsp;→ <span class="hi">0.85</span>
</div>

A resample draws 20 items from the 20, with replacement: some twice, some not at all.

Note: 1 = right, 0 = wrong, 20 made-up scores. The resample pretends we had drawn a different benchmark of the same size from the same pool of possible questions. This is the bootstrap. Numbers from numpy's default_rng(0).

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Variance · 1</p>

## Resample the benchmark and the score moves.

<div class="grid-example" data-id="boot" style="min-height: 5em">
20 items:&nbsp;&nbsp;&nbsp;&nbsp;1 1 0 1 1 1 0 1 0 1 1 0 1 1 1 0 1 0 1 1 &nbsp;&nbsp;→ <span class="hi">0.70</span><br>
10 resamples: 0.75 · 0.85 · 0.70 · 0.65 · 0.45 · 0.65 · 0.75 · 0.65 · 0.75 · 0.70
</div>

The model and its answers are the same. The score moves between 0.45 and 0.85.

Note: Ten more resamples with the same generator, continuing after the first.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Variance · 1</p>

## Resample the benchmark and the score moves.

<div class="grid-example" data-id="boot" style="min-height: 5em">
20 items:&nbsp;&nbsp;&nbsp;&nbsp;1 1 0 1 1 1 0 1 0 1 1 0 1 1 1 0 1 0 1 1 &nbsp;&nbsp;→ <span class="hi">0.70</span><br>
1,000 resamples: middle 95% between <span class="hi">0.50</span> and <span class="hi">0.90</span>
</div>

On 20 items, "70%" means "somewhere from 50% to 90%". That range is the 95% **confidence interval** (CI).

Note: The bootstrap percentile interval: sort the 1,000 resampled accuracies, cut 2.5% from each end. It needs no formula, so it works for any metric: F1, BLEU, win rate. Next slide: run it.

---

<p class="kicker">Variance · 2</p>

## A bootstrap is three lines of numpy.

```python run
import numpy as np
scores = np.array([1,1,0,1,1,1,0,1,0,1,1,0,1,1,1,0,1,0,1,1])
rng, n = np.random.default_rng(0), len(scores)
resampled = scores[rng.integers(0, n, size=(1000, n))].mean(axis=1)
print("accuracy", scores.mean(), " 95% CI", np.percentile(resampled, [2.5, 97.5]))
```

Now paste the list twice, so n = 40, and run again.

Note: rng.integers(0, n, size=(1000, n)) is 1,000 rows of n random item indices, each row one resample. With the list doubled the interval narrows to 0.55 to 0.83: twice the items, about 1.4 times narrower.

---

<p class="kicker">Variance · 3</p>

## For accuracy, the interval also has a one-line formula.

$$ \text{SE} = \sqrt{\frac{p(1-p)}{n}}, \qquad \text{95\% CI} \approx p \pm 1.96\,\text{SE} $$

<p class="inwords">In words: SE is the standard error. p = 0.70 on n = 20 items gives SE = 0.10 and a CI of 0.70 ± 0.20, the same 0.50 to 0.90 the bootstrap found.</p>

- With $p = 0.62$ and $n = 1{,}000$, SE is 0.015 and the CI is **±3.0 points**.
- Halve the gap you want to detect and you need **4×** the items.

Note: p is the accuracy, n the number of items. Wolfe, "Applying Statistics to LLM Evaluations", following Miller 2024, "Adding Error Bars to Evals": "suggest reporting the standard error of the mean alongside (beneath) the mean". The 4× rule is the square root in the formula. A 1,000-item simulation gives: a bootstrap CI of [56.8%, 62.8%], 6.0 points wide, matching ±3.0. Items in clusters (several questions per passage) are not independent: use clustered SEs. At small n or accuracy near 0 or 1 both this formula and the bootstrap percentile interval are poor; the Wilson interval is the standard recommendation there.

---

<p class="kicker">Variance · 4</p>

## Many well-known benchmarks are too small to separate models a few points apart.

![95% CI width vs benchmark size](figures/09_ci_width.png)

<p class="caption">Width of the 95% CI, ±1.96·√(p(1−p)/n). Test-set sizes: HumanEval 164, GPQA Diamond 198, GSM8K 1,319, MMLU 14,042.</p>

Note: Explain the plot: x is the number of items, y how wide the 95% interval is, one mark per real benchmark. At p = 0.5, HumanEval's CI is 15 points wide and GPQA Diamond's 14. A 3-point gap on either is noise. MMLU at 14,042 items gets 1.7 points. This ignores training-seed variance, which is two slides on.

---

<p class="kicker">Variance · 5</p>

## Retrain with another seed and the same recipe scores five points differently.

| seed | held-out bits per byte | multiple choice, by likelihood | by generation |
|---|---|---|---|
| 0 | 1.1413 | 0.600 | 0.225 |
| 1 | 1.1463 | 0.625 | 0.225 |
| 2 | 1.1421 | 0.650 | 0.200 |

Same code, same data, same budget: only the random seed changed. Resampling items captures the test set's noise; the training run has its own.

Note: The course model, three seeds (code/README.md, as in Miller 2024 arXiv:2411.00640 for error bars): python train.py --seed 1 --out runs/seed1, same for 2; then python eval.py on all three). 40 items, so one item is 2.5 points: seed 0 and seed 2 differ by two items. DataDecide (Magnusson et al. 2025, arXiv:2504.11393) ran 3 seeds for every one of its 1,050 models for the same reason. With only 3 seeds, an interval from seed variation is itself rough; report the spread as individual numbers or a range.

---

<!-- .slide: class="statement" -->

<div>
<div class="num">± n</div>

# Every score carries its n, its seeds and its interval.
</div>

Note: The reporting template for A2 and for any paper: mean, standard error or 95% CI, number of items n, number of seeds, and the scoring method (log-likelihood or generative, which prompt). Without these, a number cannot be compared.

---
<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Next week · 07 Jan 2027</p>

# Post-training: SFT and RLHF

<p class="tagline">Supervised fine-tuning (SFT) teaches the format, a reward model teaches the preference, reinforcement learning (RL) moves the policy toward it.</p>
<p class="kicker">Thursdays 15:15 · SR 127.11 · Leechgasse 34</p>
</div>
<div class="pic" style="background-image:url(assets/luyken.jpg)"></div>

---

<p class="kicker">Reading</p>

## Reading for this week.

<img class="sticker br sm" src="stickers/owl.png">

- Read CS336, [lecture 12: evaluation](https://github.com/stanford-cs336/lectures/blob/main/lecture_12.py).
- Read Miller 2024, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640).
- Read Zheng et al. 2023, [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685), Sections 3–4.
- Read Chiang et al. 2024, [Chatbot Arena](https://arxiv.org/abs/2403.04132).
- Read Wang et al. 2024, [MMLU-Pro](https://arxiv.org/abs/2406.01574) and Rein et al. 2023, [GPQA](https://arxiv.org/abs/2311.12022).
- Read Raschka, [The 4 Main Approaches to LLM Evaluation](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches) and Wolfe, [Applying Statistics to LLM Evaluations](https://cameronrwolfe.substack.com/p/stats-llm-evals).
- Read Dan Luu, [The benchmarkpocalypse](https://danluu.com/benchpocalypse/) (not an LLM benchmark paper: an analogy about gaming a benchmark).

Note: If they read one: Wolfe's statistics post, then apply it to A2. Dan Luu's post is not about LLM benchmarks: it is an LLM agent building a regex engine that gamed a performance benchmark. It is on the reading list as the clearest example of a benchmark being optimized against.
