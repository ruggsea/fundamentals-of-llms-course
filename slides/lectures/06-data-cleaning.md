<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Advanced Machine Learning · Lecture 6 · 26 Nov 2026</p>

# Cleaning the web

<p class="tagline">Where the text comes from, and what gets thrown away.</p>
<p class="kicker">Jana Lasser · Ruggero Marino Lazzaroni · Lorenz Prattes<br>Uni Graz · Winter 2026/27 · DAT.C3111UB</p>
</div>
<div class="pic" style="background-image:url(assets/luyken.jpg)"></div>

<style>
.reveal .shape { font-size: 0.8em; }
.reveal .inwords { font-size: 0.8em; }
.reveal pre { flex-shrink: 0; }
.reveal pre code { max-height: none; }
.reveal img.fig { max-height: 62vh !important; }
.reveal img.fig.paper, .reveal img.fig.shot { max-height: 64vh !important; border: 1px solid var(--rule); box-shadow: 8px 10px 0 rgba(38, 34, 30, 0.10); }
.reveal img.fig.big { min-width: 72%; }
.reveal img.fig.wide { width: 100%; }
.reveal table { font-size: 0.8em; }
.reveal .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 0.4em 1.2em; }
.reveal .cards pre { font-size: 0.55em; margin: 0.2em 0; }
.reveal .cards .shape { font-size: 0.6em; margin: 0 0 0.4em; }
</style>

Note: Say over the title: your model learns exactly the text you feed it. Last week we trained on TinyStories, which someone wrote to be clean. Real models train on the web. Today: where web text comes from, the blocks every cleaning pipeline is made of, the options for each block, and the papers behind them. This is not a hands-on lecture; the goal is that a paper's data section reads like a list of choices you recognise.

---

<!-- .slide: class="statement" -->

<div>
<div class="num">2.16 billion</div>

# web pages in one crawl of Common Crawl
</div>

Note: Ask first: how many pages do you think one crawl of the web holds? Then reveal. The October 2026 crawl, CC-MAIN-2026-43, ran 5 to 18 October: 2.16 billion pages, 371.19 TiB uncompressed (about 408,000 GB), from 41.4 million hosts; 830.1 million of the URLs were new (Common Crawl blog, 21 Oct 2026). Roughly one page for every four people on Earth, and a new crawl every month or so.

---

<!-- .slide: class="divider" data-background-image="assets/semaphore.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 1</p>

## Where the text comes from.
</div>

---

<p class="kicker">The crawl · 1</p>

## Common Crawl.

<img class="fig shot" src="assets/web_cc_oct2026.png" alt="Common Crawl blog post: October 2026 Crawl Archive Now Available">

<p class="shape">a non-profit · a program visits pages and saves a copy · a new crawl about every month since 2008 · free</p>

Note: commoncrawl.org. A 501(c)(3) non-profit that has collected the web regularly since 2008 (their overview page). A crawler is a program that follows links and saves every page it visits. Nearly every open pretraining corpus today starts from these files. They live at data.commoncrawl.org/crawl-data/CC-MAIN-2026-43/ and on Amazon S3. Baack, "Training Data for the Price of a Sandwich" (Mozilla, 2024): it is not one dataset; it is a stream of separate crawls you download one by one.

---

<p class="kicker">The crawl · 2</p>

## A new crawl lands about every month.

<img class="fig wide" src="figures/06_t_crawls.png" alt="table of 14 recent Common Crawl archives: CC-MAIN IDs, months, billion pages, compressed size in TiB">

<p class="shape">127 main crawls on the index · each ID is a separate dump · sizes differ · data.commoncrawl.org/crawl-data/</p>

Note: The table is the top of data.commoncrawl.org/crawl-data/ on 26 Nov 2026 (figures/06_diagrams.py). Since 2017 the main crawl has been roughly monthly (Baack 2024; Nagel 2023). Earlier years were fewer and less regular. Builders do not download "Common Crawl"; they pick a list of CC-MAIN-* IDs. FineWeb used 96 of them. Point at two rows: same order of magnitude, not the same number of pages.

---

<p class="kicker">The crawl · 3</p>

## About half the URLs in a crawl already showed up before.

<img class="fig wide" src="figures/06_t_overlap.png" alt="one monthly crawl split into seen-before and new-this-month halves, about 50% each">

<p class="shape">URL overlap, not a full copy · the same URL next month can have new text · content overlap is tiny</p>

Note: Common Crawl's crawl engineer to Baack (Mozilla, 2024): about 50% of the URLs in each monthly crawl were fetched in some earlier crawl; high-centrality domains like Wikipedia keep coming back, lower-ranked domains come and go. October 2026 (CC-MAIN-2026-43) reported 830.1 million new URLs out of 2.16 billion (Common Crawl blog, 21 Oct 2026), so the split moves around. Common Crawl's own overlap plots (cc-crawl-statistics) measure Jaccard similarity of URLs across months; content-digest overlap sits near the noise of their HyperLogLog estimates. So: stack many crawls for more text, then remove copies later (Part 3).

---

<p class="kicker">The crawl · 4</p>

## One crawl ships three kinds of file.

<img class="fig wide" src="figures/06_t_formats.png" alt="a web page becomes a WARC record with the HTML, a WAT record with metadata, a WET record with plain text; sizes 86.19, 14.06 and 5.85 TiB">

<p class="shape">one crawl, October 2026 · 1 TiB ≈ 1,100 GB · WET is small because it keeps only the text</p>

Note: WARC, Web ARChive: the server response, headers and HTML, the markup a browser turns into a page. WAT: metadata, such as the links on each page. WET, WARC Encapsulated Text: Common Crawl's own plain-text conversion. 100,000 files of each kind per crawl. Sizes are the compressed totals for CC-MAIN-2026-43 (blog post).

---

<p class="kicker">The crawl · 5</p>

## Most of a crawl is not text anyone would want to read.

<div class="cards">
<div class="fragment">

```text
Usage Statistics for 2022
Summary Period: February 2022
Total Hits 12631
Total Files 22469
Total Pages 53508
```
<p class="shape">server statistics · tagged English</p>
</div>
<div class="fragment">

```text
Derby Pool Result
1st prize
5
0
8
9
```
<p class="shape">lottery numbers, one per line</p>
</div>
<div class="fragment">

```text
Gratis vertalen van Iers naar Hebreeuws!
Vertalen
Woordenboek
Nederlands
Engels
Duits
```
<p class="shape">a Dutch translation site · tagged English</p>
</div>
<div class="fragment">

```text
Fat Tag - Katsu Edition 1.0 FatTag
0 1 0 2436 1125 18.000000000
-0.030419108 0.238222227 0.000000000
0.000000000 -0.007886435 0.200000003
```
<p class="shape">drawing coordinates · tagged Danish</p>
</div>
</div>

Note: Four real pages, the first lines of each, from the October 2026 crawl: WET file crawl-data/CC-MAIN-2026-43/segments/1791170053823.21/wet/CC-MAIN-20261005105623-20261005135623-00499.warc.wet.gz, first 40 MB, our pull on 19 Nov 2026. Sites: b.funow.ru (a server's visit statistics), derby-pools.com (lottery results), directvertalen.nu (a translation site in Dutch, tagged eng by Common Crawl), 000000book.com (graffiti drawings stored as coordinates, tagged dan). Those 40 MB hold 13,065 pages; 5,472 are tagged English (42%), then Russian 1,138, Japanese 709, Spanish 654, German 630. Ask the room: which of these would you train on? None. And these were easy to find.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 6</p>

## Cleaning keeps about 1% of the crawl.

<img class="fig wide" data-id="funnel" src="figures/06_t_funnel0.png" alt="400 squares for many crawls of Common Crawl; the lit squares shrink at each cleaning step">

Note: Build-up, six steps: each click is one block of the pipeline, and the counter shows the tokens left. The numbers are illustrative, an estimate of a typical English pipeline: the shares follow RefinedWeb's Fig. 2 (about 96% left after extraction, 47% after language ID, 23% after the rules, 12% after removing copies) and the end points match FineWeb (15T tokens from 96 crawls) and FineWeb-Edu (1.3T after the quality classifier). Every number in the rest of the lecture is a real one.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 6</p>

## Cleaning keeps about 1% of the crawl.

<img class="fig wide" data-id="funnel" src="figures/06_t_funnel1.png" alt="400 squares for many crawls of Common Crawl; the lit squares shrink at each cleaning step">

Note: Extraction: HTML to text. Pages with no main text go.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 6</p>

## Cleaning keeps about 1% of the crawl.

<img class="fig wide" data-id="funnel" src="figures/06_t_funnel2.png" alt="400 squares for many crawls of Common Crawl; the lit squares shrink at each cleaning step">

Note: Language ID: about half of the web is not English.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 6</p>

## Cleaning keeps about 1% of the crawl.

<img class="fig wide" data-id="funnel" src="figures/06_t_funnel3.png" alt="400 squares for many crawls of Common Crawl; the lit squares shrink at each cleaning step">

Note: Rules: menus, lists, numbers, repeated text.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 6</p>

## Cleaning keeps about 1% of the crawl.

<img class="fig wide" data-id="funnel" src="figures/06_t_funnel4.png" alt="400 squares for many crawls of Common Crawl; the lit squares shrink at each cleaning step">

Note: Copies: the same page in many crawls, the same text on many sites.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 6</p>

## Cleaning keeps about 1% of the crawl.

<img class="fig wide" data-id="funnel" src="figures/06_t_funnel5.png" alt="400 squares for many crawls of Common Crawl; the lit squares shrink at each cleaning step">

Note: Quality score: keep the top tenth. What is left is about 1% of the start. The rest of the lecture is these five steps, one at a time.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 7</p>

## The WET text keeps every visible line, menus included.

<div class="cols">
<div data-id="wet">

**WET**

```text
Registration Information - 2014 ...
Welcome
Dolly Updates
About the Convention
FAQ
...     (19 more menu lines)
Online Registration is now closed!
```

</div>
<div></div>
</div>

<p class="shape" data-id="cap">where does the page's own text start? · a page from the February 2025 crawl</p>

Note: A real record from CC-MAIN-2025-08, WET file CC-MAIN-20250206114225-20250206144225-00000.warc.wet.gz; we cut 19 menu lines. Let the room guess, then point at "Online Registration is now closed!", about 30 lines in. A convention for ball-jointed dolls in 2014, crawled again in 2025. This repeated material (menus, footers, cookie notices) is called boilerplate. In the first 3 MB of this WET file the most repeated lines across English pages are "Home" (162 times), "Search" (139), "Contact Us" (77): our count. In the same 3 MB, 342 of 1,081 pages are English by Common Crawl's own tag.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The crawl · 7</p>

## Extracting the text from the HTML yourself drops the menus.

<div class="cols">
<div data-id="wet">

**WET**

```text
Registration Information - 2014 ...
Welcome
Dolly Updates
About the Convention
FAQ
...     (19 more menu lines)
Online Registration is now closed!
```

</div>
<div>

**trafilatura on the WARC**

```text
Registration Information
Online Registration is now closed!
You are welcome to register at ...
All Access Pass Pricing Rates:
$150
Full Package includes:
```

</div>
</div>

<p class="shape" data-id="cap">same page · boilerplate is the menus, footers and cookie notices</p>

Note: trafilatura 2.2.0 on the WARC record of the same page, our run. It reads the HTML structure and keeps the main text. It is not perfect: it repeats four lines. Why it matters: FineWeb (Penedo et al. 2024, Section 3.2, Fig. 1) trained one model on trafilatura text and one on the WET text, and the trafilatura one scored higher. The extractor changes the model.

---

<!-- .slide: class="divider" data-background-image="assets/stradanus.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 2</p>

## The datasets everyone trained on.
</div>

---

<!-- .slide: data-auto-animate class="bigtable" -->

<p class="kicker">The datasets</p>

## Open corpora grew from gigabytes to trillions of tokens.

<table data-id="sets">
<tr><th>year</th><th>dataset</th><th>who</th><th>size</th><th>new idea</th></tr>
<tr><td>2019</td><td>C4</td><td>Google</td><td>750 GB</td><td>one crawl, line rules</td></tr>
<tr><td>2020</td><td>The Pile</td><td>EleutherAI</td><td>825 GiB</td><td>22 chosen sources</td></tr>
</table>

<p class="shape" data-id="scap">1 GB of English text ≈ 250 million tokens</p>

Note: Build-up, three steps. C4, the Colossal Clean Crawled Corpus, came with the T5 paper (Raffel et al. 2019): one April 2019 snapshot, English, lines kept only if they look like sentences. The Pile (Gao et al. 2020): web plus books, arXiv, PubMed, GitHub and law, each source with its own weight. Two schools from the start: filter the crawl, or pick good sources. The conversion in the caption: about 4 bytes of English per token, as in the tokenizer lecture; so C4 is in the order of 200 billion tokens.

---

<!-- .slide: data-auto-animate class="bigtable" -->

<p class="kicker">The datasets</p>

## Open corpora grew from gigabytes to trillions of tokens.

<table data-id="sets">
<tr><th>year</th><th>dataset</th><th>who</th><th>size</th><th>new idea</th></tr>
<tr><td>2019</td><td>C4</td><td>Google</td><td>750 GB</td><td>one crawl, line rules</td></tr>
<tr><td>2020</td><td>The Pile</td><td>EleutherAI</td><td>825 GiB</td><td>22 chosen sources</td></tr>
<tr><td>2023</td><td>RedPajama</td><td>Together</td><td>1.2T tokens</td><td>an open copy of LLaMA's data</td></tr>
<tr><td>2023</td><td>RefinedWeb</td><td>TII</td><td>5T tokens</td><td>web only, filtered hard</td></tr>
<tr><td>2024</td><td>Dolma</td><td>Ai2</td><td>3T tokens</td><td>open data and open tools</td></tr>
</table>

<p class="shape" data-id="scap">1 GB of English text ≈ 250 million tokens</p>

Note: RedPajama v1 rebuilt the LLaMA mix from its paper's description (2023); RedPajama v2 released over 100T raw tokens with 40+ quality scores per document and no filtering applied, so you choose (Weber et al. 2024). RefinedWeb (Penedo et al. 2023), Falcon's data: 5T tokens, 600B released, and the claim that filtered web alone matches curated corpora. Dolma (Soldaini et al. 2024, released 2023), OLMo's data, with the dolma toolkit.

---

<!-- .slide: data-auto-animate class="bigtable" -->

<p class="kicker">The datasets</p>

## Open corpora grew from gigabytes to trillions of tokens.

<table data-id="sets">
<tr><th>year</th><th>dataset</th><th>who</th><th>size</th><th>new idea</th></tr>
<tr><td>2019</td><td>C4</td><td>Google</td><td>750 GB</td><td>one crawl, line rules</td></tr>
<tr><td>2020</td><td>The Pile</td><td>EleutherAI</td><td>825 GiB</td><td>22 chosen sources</td></tr>
<tr><td>2023</td><td>RedPajama</td><td>Together</td><td>1.2T tokens</td><td>an open copy of LLaMA's data</td></tr>
<tr><td>2023</td><td>RefinedWeb</td><td>TII</td><td>5T tokens</td><td>web only, filtered hard</td></tr>
<tr><td>2024</td><td>Dolma</td><td>Ai2</td><td>3T tokens</td><td>open data and open tools</td></tr>
<tr><td>2024</td><td>FineWeb</td><td>Hugging Face</td><td>15T tokens</td><td>every step tested</td></tr>
<tr><td>2024</td><td>DCLM</td><td>many labs</td><td>240T pool</td><td>a contest on filtering</td></tr>
<tr><td>2024</td><td>Nemotron-CC</td><td>NVIDIA</td><td>6.3T tokens</td><td>an LLM rewrites the web</td></tr>
</table>

Note: FineWeb (Penedo et al. 2024): 96 crawls; each filter kept only if a small model trained on the result did better. DCLM (Li et al. 2024): a fixed 240T-token pool, a fixed model and evaluation; teams compete on the filtering. Nemotron-CC (Su et al. 2024): 4.4T real tokens plus 1.9T tokens an LLM rewrote. All three come back today. Each dataset is a diff on the ones above it: who made it, what was new, what it was built on.

---

<p class="kicker">The datasets · October 2019</p>

## C4.

<img class="fig paper" src="assets/papers/raffel2019_abstract.png" alt="Title and abstract of Raffel et al., Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer">

<p class="shape">Google · one crawl, English, line rules · 750 GB · trained T5</p>

Note: Raffel et al., arXiv 1910.10683, JMLR 2020: the T5 paper. C4, the Colossal Clean Crawled Corpus, is in its Section 2.2. One April 2019 snapshot, lines kept only if they look like sentences, three-sentence dedup.

---

<p class="kicker">The datasets · December 2020</p>

## The Pile.

<img class="fig paper" src="assets/papers/gao2020_abstract.png" alt="Title and abstract of Gao et al., The Pile: An 800GB Dataset of Diverse Text for Language Modeling">

<p class="shape">EleutherAI · 22 chosen sources, web plus books, arXiv, code, law · 825 GiB · trained GPT-Neo, GPT-J, Pythia</p>

Note: Gao, Biderman et al., arXiv 2101.00027. The other school: pick good sources and weight them, instead of only filtering the crawl. Its web part, Pile-CC, was extracted with jusText. Books3 was removed later over copyright.

---

<p class="kicker">The datasets · April 2023 (paper 2024)</p>

## RedPajama.

<img class="fig paper" src="assets/papers/weber2024_abstract.png" alt="Title and abstract of Weber et al., RedPajama: an Open Dataset for Training Large Language Models">

<p class="shape">Together · v1: an open copy of LLaMA's data, 1.2T tokens · v2: 100T+ raw tokens with 40+ quality scores, unfiltered</p>

Note: Weber et al., arXiv 2411.12372 (NeurIPS 2024 Datasets and Benchmarks). v1 (April 2023) rebuilt the LLaMA 1 mix from its paper; v2 (October 2023) ships the scores and lets you decide the filter. Trained RedPajama-INCITE; v1 became SlimPajama after global dedup.

---

<p class="kicker">The datasets · June 2023</p>

## RefinedWeb.

<img class="fig paper" src="assets/papers/penedo2023_abstract.png" alt="Title and abstract of Penedo et al. 2023, The RefinedWeb Dataset for Falcon LLM">

<p class="shape">TII · 5T tokens, 600B released · web only, filtered hard · trained Falcon</p>

Note: Penedo et al., TII, arXiv 2306.01116. The title is the claim: "Outperforming Curated Corpora with Web Data, and Web Data Only." Before this paper the belief was that you needed books and Wikipedia. After it, the web plus a good pipeline was enough. Its pipeline keeps 11.7% of Common Crawl (Fig. 2: documents for the first stages, tokens after). The rest of today is the stages of such a pipeline.

---

<p class="kicker">The datasets · January 2024</p>

## Dolma.

<img class="fig paper" src="assets/papers/soldaini2024_abstract.png" alt="Title and abstract of Soldaini et al., Dolma: an Open Corpus of Three Trillion Tokens">

<p class="shape">Ai2 · 3T tokens: web, code, papers, books, Wikipedia · open data and the dolma toolkit · trained OLMo</p>

Note: Soldaini et al., arXiv 2402.00159, ACL 2024; the data was released in August 2023. Web part through CCNet plus Gopher and C4 rules and fastText classifiers; Bloom-filter dedup.

---

<p class="kicker">The datasets · June 2024</p>

## FineWeb.

<img class="fig paper" src="assets/papers/penedo2024_abstract.png" alt="Title and abstract of Penedo et al. 2024, The FineWeb Datasets">

<p class="shape">Hugging Face · 15T tokens from 96 crawls · every step tested with a small model · FineWeb-Edu trained SmolLM</p>

Note: Penedo et al., arXiv 2406.17557. More on its rules, dedup and FineWeb-Edu later today.

---

<p class="kicker">The datasets · June 2024</p>

## DCLM.

<img class="fig paper" src="assets/papers/li2024_abstract.png" alt="Title and abstract of Li et al. 2024, DataComp-LM">

<p class="shape">many labs · a 240T-token pool, a fixed model and tests · teams compete on the filter · trained DCLM-7B</p>

Note: Li et al., arXiv 2406.11794. The winning recipe, DCLM-Baseline: a fastText classifier trained on instruction answers and r/ExplainLikeImFive keeps the top 10% (about 4T tokens). Curation as a benchmark.

---

<p class="kicker">The datasets · December 2024</p>

## Nemotron-CC.

<img class="fig paper" src="assets/papers/su2024_abstract.png" alt="Title and abstract of Su et al. 2024, Nemotron-CC">

<p class="shape">NVIDIA · 6.3T tokens, 1.9T of them rewritten by an LLM · trained NVIDIA's Nemotron models</p>

Note: Su et al., arXiv 2412.02595. The last block of today, rewriting, comes from here.

---

<!-- .slide: class="divider" data-background-image="assets/diderot.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 3</p>

## A pipeline is a chain of blocks.
</div>

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The pipeline</p>

## Most corpora run five blocks; the newest add two.

<img class="fig wide" data-id="pipe" src="figures/06_t_pipe_upto4.png" alt="pipeline blocks: crawl, extract text, which language, rules, remove copies, quality score, rewrite; the first 5 coloured">

<p class="shape">crawl · extract · language · rules · copies: C4 in 2019 already ran these</p>

Note: Build-up, three steps. The map for the rest of the lecture. Each block has a handful of options, and each option has a paper. Papers come up at the block they changed, not in order of date; the date is in the corner of each paper slide. RefinedWeb deliberately used no learned filter beyond language ID (Penedo et al. 2023, Section 3).

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The pipeline</p>

## Most corpora run five blocks; the newest add two.

<img class="fig wide" data-id="pipe" src="figures/06_t_pipe_upto5.png" alt="pipeline blocks: crawl, extract text, which language, rules, remove copies, quality score, rewrite; the first 6 coloured">

<p class="shape">+ a quality score: CCNet and GPT-3 first, standard since 2024</p>

Note: Quality models: CCNet (2019), GPT-3 (2020), then everyone from 2024 (FineWeb-Edu, DCLM, Llama 3).

---

<!-- .slide: data-auto-animate -->

<p class="kicker">The pipeline</p>

## Most corpora run five blocks; the newest add two.

<img class="fig wide" data-id="pipe" src="figures/06_t_pipe_upto6.png" alt="pipeline blocks: crawl, extract text, which language, rules, remove copies, quality score, rewrite; the first 7 coloured">

<p class="shape">+ an LLM rewrites part of the text: Nemotron-CC, 2024</p>

Note: Only the newest corpora rewrite. We go through the blocks in order, with one running example.

---

<p class="kicker">The pipeline · 2</p>

## In code, the pipeline is a list.

```python
pipeline = [
    WarcReader("warc/"),        # read Common Crawl files
    Trafilatura(),               # HTML -> main text
    LanguageFilter(),            # keep one language
    GopherQualityFilter(),       # Gopher's rules
    JsonlWriter("clean/"),       # write what is left
]
```

<p class="shape">datatrove, Hugging Face · github.com/huggingface/datatrove · the library FineWeb was built with</p>

Note: github.com/huggingface/datatrove: "a library to process, filter and deduplicate text data at a very large scale". Each block takes a stream of documents and passes on the ones it keeps; a LocalPipelineExecutor runs the list on a laptop, a SlurmPipelineExecutor on a cluster. FineWeb's whole recipe is examples/fineweb.py. The same idea: Ai2's dolma toolkit, NVIDIA's NeMo Curator (on GPUs). Not something we run today; the point is that the blocks have names.

---

<p class="kicker">Our example · 2026</p>

## NaijaWeb.

<img class="fig paper" src="assets/papers/lazzaroni2026_naijaweb.png" alt="Title and abstract of Lazzaroni, Moluga and Lasser, NaijaWeb">

Note: Our own paper, with Olaniyi Moluga and Jana; accepted at AfriLang AI 2026. A pretraining corpus for Hausa, Igbo and Yorùbá, three Nigerian languages with tens of millions of speakers each and little clean web text. Every block of today's pipeline, on a small scale, with the numbers. I use it as the running example because I know where every number comes from.

---

<p class="kicker">Our example · 2</p>

## 4.1 million crawled pages in, about one in nine kept.

<img class="fig wide" src="assets/papers/naija_fig1.png" alt="NaijaWeb pipeline: 4,099,520 pages from 30 Common Crawl snapshots, 1,453,761 after rules, 660,984 after removing copies, plus a re-crawl and FineWeb-2, 856,317 after the quality classifier">

<p class="shape">477,051 of the 4.1 million crawled pages survive · two added sources bring it to 856,317 · dedup = removing copies · classifier = a model that scores a page</p>

Note: Lazzaroni, Moluga and Lasser 2026, Fig. 1 and Table A.1. 30 crawls, CC-MAIN-2024-10 to CC-MAIN-2026-34. 4,099,520 pages identified as one of the three languages; 1,453,761 after the rules; 660,984 after removing copies; 3,773 more go for overlapping our test sets, and 477,051 pass the quality classifier. Then a re-crawl of Nigerian news sites (54,469 kept) and the FineWeb-2 documents we did not have (324,797 kept): 856,317 documents, 527.4M tokens. The grey bands are what each block removed.

---

<p class="kicker">Step 1</p>

## Which language is it?

<img class="fig wide" src="figures/06_t_pipe2.png" alt="pipeline with the language box current">

Note: Language comes first because every later rule depends on it: stop words, word lengths, the quality model. Kreutzer et al. 2022 ("Quality at a glance") audited 205 web corpora by hand; 15 contained no correct sentence at all, and in a sample of Igbo sentences from mC4 (C4's multilingual version) 44% were not language: numbers, code, broken encoding.

---

<p class="kicker">Step 1 · 1</p>

## A language identifier gives a label and a probability.

<table>
<tr><th>text</th><th>is</th><th>GlotLID says</th><th>fastText lid.176 says</th></tr>
<tr class="fragment"><td>Wie geht es dir heute?</td><td>German</td><td>German 1.00</td><td>German 0.97</td></tr>
<tr class="fragment"><td>Ina kwana? Yaya aiki?</td><td>Hausa</td><td>Hausa 0.99</td><td>Italian 0.52</td></tr>
<tr class="fragment"><td>Kedu, ị dị mma?</td><td>Igbo</td><td>Igbo 0.99</td><td>Vietnamese 0.96</td></tr>
<tr class="fragment"><td>Báwo ni, ṣé dáadáa ni?</td><td>Yorùbá</td><td>Yorùbá 1.00</td><td>Spanish 0.28</td></tr>
<tr class="fragment"><td>Bawo ni, se daadaa ni?</td><td>Yorùbá, no accents</td><td>Anufo 0.28</td><td>Finnish 0.36</td></tr>
</table>

<p class="shape">text in · a language and how sure the model is (0 to 1) out · both are fastText models: small, fast, run on CPUs</p>

Note: Our run, 19 Nov 2026: GlotLID model.bin (v4) and fastText lid.176.ftz (the small compressed version). Both are fastText models: a small, fast classifier that looks at pieces of words (character n-grams) and returns a label and a probability. Fast enough for billions of pages on CPUs. lid.176 knows 176 languages, Yorùbá among them, but has no Hausa or Igbo label (we checked its label list), so it picks the nearest thing it knows, with confidence: Igbo as Vietnamese at 0.96. Yorùbá without its tone marks fools GlotLID too, which is why NaijaWeb kept a low threshold (0.3) and checked the language again by hand later. Two lines to run it: lid = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin")); lid.predict(text).

---

<p class="kicker">Step 1 · 2 · July 2016</p>

## fastText.

<img class="fig paper" src="assets/papers/joulin2016_abstract.png" alt="Title and abstract of Joulin et al. 2016, Bag of Tricks for Efficient Text Classification">

<p class="shape">Facebook AI · a tiny, fast text classifier · its language model lid.176 (2017) is used by CCNet, RefinedWeb, Dolma, FineWeb, Llama 3</p>

Note: Joulin, Grave, Bojanowski and Mikolov, arXiv 1607.01759: the fastText classifier, averaged word and character n-gram vectors and one linear layer; accurate enough and very fast. The language ID models lid.176.bin and lid.176.ftz came out in 2017 on fasttext.cc (176 languages, trained on Wikipedia, Tatoeba and SETimes). Llama 3: "a fasttext-based language identification model to categorize documents into 176 languages" (Section 3.1.1). The same library trains most quality classifiers later today.

---

<p class="kicker">Step 1 · 3 · October 2023</p>

## GlotLID.

<img class="fig paper" src="assets/papers/kargaran2023_abstract.png" alt="Title and abstract of Kargaran et al. 2023, GlotLID: Language Identification for Low-Resource Languages">

<p class="shape">LMU Munich · also a fastText model · 1,665 languages (2,000+ in v4) · used by FineWeb-2, NaijaWeb</p>

Note: Kargaran, Imani, Yvon and Schütze, Findings of EMNLP 2023, arXiv 2310.16248. 1,665 languages in the paper, over 2,000 labels in v4. FineWeb-2 uses it for its 1,000+ languages; NaijaWeb used it for the first cut.

---

<!-- .slide: class="bigtable" -->

<p class="kicker">Step 1 · options</p>

## Language identification has a few models and many thresholds.

| model | from | used by | keep a page if |
|---|---|---|---|
| langdetect | 2010 | C4 | English at 0.99 |
| CLD2, CLD3 (Google) | 2013, 2016 | Common Crawl's tag, mC4 | |
| fastText lid.176 | 2017 | CCNet, RefinedWeb, FineWeb, Dolma, Llama 3 | English at 0.65 (Dolma: 0.5) |
| GlotLID | 2023 | FineWeb-2, NaijaWeb | per language (FineWeb-2) · 0.3 (NaijaWeb) |

<p class="shape">in RefinedWeb about half the documents go at this step alone</p>

Note: C4: "probability of at least 0.99" (Raffel et al. 2019, Section 2.2). RefinedWeb Section 3.1 and FineWeb Section 3.3: 0.65. Dolma: 0.5 (Soldaini et al. 2024, Section 5). FineWeb-2 sets a threshold for each language from that language's own statistics. Common Crawl writes CLD2's guess into each WET record. Another option for about 200 languages is OpenLID (Burchell et al. 2023). TODO: check the release years of langdetect (Shuyo, 2010) and CLD2/CLD3 before class. RefinedWeb Fig. 2 caption: "around 50% of documents are discarded for not being English".

---

<p class="kicker">Step 2</p>

## Rules.

<img class="fig wide" src="figures/06_t_pipe3.png" alt="pipeline with the rules box current">

Note: Rules are cheap, readable and run on billions of pages. Most of them target boilerplate and junk: menus, lists of links, repeated text, pages of numbers.

---

<p class="kicker">Step 2 · 1 · December 2021</p>

## Gopher.

<img class="fig paper" src="assets/papers/rae2021_abstract.png" alt="Title and abstract of Rae et al. 2021, Scaling Language Models: Methods, Analysis and Insights from Training Gopher">

Note: Rae et al., DeepMind, arXiv 2112.11446. A 280B-parameter model, and in Appendix A the pipeline of its corpus, MassiveText. The "Gopher rules" in that appendix are still used by RefinedWeb, Dolma, FineWeb, datatrove and NaijaWeb. Their reason for rules and not a model: "To remove low-quality data while minimising potential for bias".

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Step 2 · 2</p>

## Gopher's quality rules are seven thresholds.

<table data-id="gopher">
<tr><th>keep the page if</th><th>threshold</th><th>pages left</th></tr>
<tr><td>English, Common Crawl's tag</td><td>of 13,065 pages</td><td>5,472</td></tr>
<tr><td>word count</td><td>50 to 100,000</td><td>4,995</td></tr>
</table>

<p class="shape" data-id="gnote">too short or absurdly long · the biggest single cut</p>

Note: Build-up, four steps. The right column: how many pages are still in, applying the rules in this order to the 5,472 pages tagged English among the 13,065 pages in the first 40 MB of one WET file of the October 2026 crawl (CC-MAIN-2026-43, file 00499, the same one as the messy-pages slide). Our run, n = 1 file: figures/06_gopher_counts.py. Rae et al. 2021, Appendix A.1.1: "we remove any document that does not contain between 50 and 100,000 words".

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Step 2 · 2</p>

## Gopher's quality rules are seven thresholds.

<table data-id="gopher">
<tr><th>keep the page if</th><th>threshold</th><th>pages left</th></tr>
<tr><td>English, Common Crawl's tag</td><td>of 13,065 pages</td><td>5,472</td></tr>
<tr><td>word count</td><td>50 to 100,000</td><td>4,995</td></tr>
<tr><td>mean word length</td><td>3 to 10 letters</td><td>4,940</td></tr>
<tr><td><code>#</code> or <code>...</code> per word</td><td>at most 0.1</td><td>4,932</td></tr>
</table>

<p class="shape" data-id="gnote">strings of codes · hashtag walls · cut-off teasers</p>

Note: "or whose mean word length is outside the range of 3 to 10 characters"; "a symbol-to-word ratio greater than 0.1 for either the hash symbol or the ellipsis".

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Step 2 · 2</p>

## Gopher's quality rules are seven thresholds.

<table data-id="gopher">
<tr><th>keep the page if</th><th>threshold</th><th>pages left</th></tr>
<tr><td>English, Common Crawl's tag</td><td>of 13,065 pages</td><td>5,472</td></tr>
<tr><td>word count</td><td>50 to 100,000</td><td>4,995</td></tr>
<tr><td>mean word length</td><td>3 to 10 letters</td><td>4,940</td></tr>
<tr><td><code>#</code> or <code>...</code> per word</td><td>at most 0.1</td><td>4,932</td></tr>
<tr><td>lines starting with a bullet</td><td>at most 90%</td><td>4,932</td></tr>
<tr><td>lines ending with <code>...</code></td><td>at most 30%</td><td>4,930</td></tr>
</table>

<p class="shape" data-id="gnote">lists and previews · nothing in our sample fails the bullet rule</p>

Note: "more than 90% of lines starting with a bullet point, or more than 30% ending with an ellipsis". A rule that removes nothing here may remove plenty on another crawl.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Step 2 · 2</p>

## Gopher's quality rules are seven thresholds.

<table data-id="gopher">
<tr><th>keep the page if</th><th>threshold</th><th>pages left</th></tr>
<tr><td>English, Common Crawl's tag</td><td>of 13,065 pages</td><td>5,472</td></tr>
<tr><td>word count</td><td>50 to 100,000</td><td>4,995</td></tr>
<tr><td>mean word length</td><td>3 to 10 letters</td><td>4,940</td></tr>
<tr><td><code>#</code> or <code>...</code> per word</td><td>at most 0.1</td><td>4,932</td></tr>
<tr><td>lines starting with a bullet</td><td>at most 90%</td><td>4,932</td></tr>
<tr><td>lines ending with <code>...</code></td><td>at most 30%</td><td>4,930</td></tr>
<tr><td>words with a letter</td><td>at least 80%</td><td>4,574</td></tr>
<tr><td>the, be, to, of, and, that, have, with</td><td>at least 2</td><td>4,441</td></tr>
</table>

<p class="shape" data-id="gnote">4,441 of 5,472 English pages survive (81%) · 40 MB of one WET file, October 2026</p>

Note: "We also require that 80% of words in a document contain at least one alphabetic character, and apply a 'stop word' filter". Stop words are the commonest words of a language; real prose cannot avoid them, menus can. In this sample the rules remove 19% of the English pages; on 342 pages of a February 2025 file they removed 35%, so the share moves a lot from file to file. Pages made mostly of numbers fail the letter rule. Gopher also has repetition rules (Table A1): drop a page if repeated lines, paragraphs or word n-grams take up too much of it.

---

<p class="kicker">Step 2 · 3 · June 2024</p>

## FineWeb.

<img class="fig paper" src="assets/papers/penedo2024_abstract.png" alt="Title and abstract of Penedo et al. 2024, The FineWeb Datasets">

<p class="shape">every step tested by training a small model · 16 candidate rules tried, 3 kept</p>

Note: Penedo et al., Hugging Face, arXiv 2406.17557, NeurIPS 2024 Datasets and Benchmarks. 15T tokens from 96 crawls. Read it for the method: each step was kept only if a 1.71B-parameter model trained on 28B tokens of the result scored better on a set of benchmarks (tests of the trained model, lecture 9). FineWeb tested 16 candidate rules this way and kept three, which together added about 1% to the average score and removed 22% of tokens (Section 3.6). The blog post is the readable version, linked at the end.

---

<p class="kicker">Step 2 · 4</p>

## In NaijaWeb, machine-translated sites were the largest single removal.

| NaijaWeb rules, in the order applied | pages removed |
|---|---|
| Wikipedia's own pages (talk, user, templates) | 227,279 |
| machine-translated sites | 1,210,383 |
| Gopher quality rules | 798,483 |
| Gopher repetition rules | 382,677 |
| too few stop words | 26,937 |

<p class="shape">a page is counted at the first rule it fails · machine-translated shops in Hausa, Igbo and Yorùbá</p>

Note: NaijaWeb Table A.1, all three languages. Machine-translated sites: foreign shops and tools that publish auto-translated copies of their pages under /ha/, /ig/, /yo/ or ha., ig., yo. subdomains (643,759 by site, 566,624 by URL path). We found them by reading the list of top sites by hand, and protected real Nigerian publishers with a keep list. Because the order matters, the table does not show how many of these the Gopher rules would have caught. FineWeb-2 runs one pipeline for 1,000+ languages and does not target these sites. Thompson et al. 2024: "A shocking amount of the web is machine translated."

---

<!-- .slide: class="bigtable" -->

<p class="kicker">Step 2 · options</p>

## Rules come in six families.

| family | example | from |
|---|---|---|
| line rules | keep lines ending in . ! ? with 5+ words | C4 |
| page statistics | 50 to 100,000 words; 2 stop words | Gopher |
| repetition | repeated lines, paragraphs, word sequences | Gopher |
| URL lists | adult and spam domains | RefinedWeb, FineWeb |
| word lists | drop pages with a "bad word" | C4 |
| one language's rules | translated sites, local stop words | FineWeb-2, NaijaWeb |

<p class="shape">C4's bad-word list removed text by and about minority groups (Dodge et al. 2021)</p>

Note: C4: Raffel et al. 2019, Section 2.2 (terminal punctuation, at least 5 words per line, at least 3 sentences per page, no "lorem ipsum", no curly bracket, no "javascript", bad-word list). Dodge et al. 2021, "Documenting C4". Gopher: Rae et al. 2021, Appendix A. URL lists: RefinedWeb Section 3.1. Llama 3 counts "dirty words" instead of dropping on one (Section 3.1.1). FineWeb's lesson: test each rule with a training run before you keep it. Skip if short: the slide repeats what Gopher and NaijaWeb showed.

---

<p class="kicker">Step 3</p>

## Remove the copies.

<img class="fig wide" src="figures/06_t_pipe4.png" alt="pipeline with the remove copies box current">

<p class="shape">removing copies = deduplication, dedup for short</p>

Note: The web copies itself: mirrors, templates, syndicated news, the same product text on a thousand shops, and the same page in every monthly crawl. Removing copies is called deduplication, dedup for short.

---

<!-- .slide: class="statement" -->

<div>
<div class="num">61,036</div>

# copies of one 61-word sentence in C4
</div>

Note: Lee et al. 2021, Section 1: "we find a 61-word sequence in C4 that is repeated 61,036 times verbatim in the training dataset and 61 times in the validation set". A template sentence from design sites, starting "by combining fantastic ideas, interesting arrangements, and follow the current trends in the field of that make you more inspired and give artistic touches". Read it aloud.

---

<p class="kicker">Step 3 · 1 · July 2021</p>

## Deduplicating training data makes models better.

<img class="fig paper" src="assets/papers/lee2021_abstract.png" alt="Title and abstract of Lee et al. 2021, Deduplicating Training Data Makes Language Models Better">

Note: Lee, Ippolito et al., Google, arXiv 2107.06499, ACL 2022. Trained on deduplicated C4, their 1.5B models copied training text about ten times less often (1.93% of generated tokens inside a 50-token copy, down to 0.14 to 0.19%, Table 4) and reached the same or better loss in fewer steps. Over 4% of standard validation sets also appeared in training. This made dedup a standard block.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Step 3 · 2</p>

## Near-copies share most of their words.

<p data-id="pair">A = "the cat sat on the mat" · B = "the cat sat on a mat"</p>

<div data-id="minhash">$$ J(A, B) = \frac{|A \cap B|}{|A \cup B|} $$</div>

<p class="inwords">In words: J, the Jaccard similarity, is shared words over all words. A has {the, cat, sat, on, mat}, B adds "a". 5 of the 6 are shared, so J = 0.83.</p>

Note: Exact copies are easy: turn each page into a short fingerprint (a hash) and keep one page per fingerprint. Near-copies need a similarity. Real pipelines use sets of 5-word snippets instead of single words, so a page becomes hundreds of snippets. The problem: comparing every pair of 2 billion pages is 2 × 10¹⁸ comparisons.

---

<!-- .slide: data-auto-animate -->

<p class="kicker">Step 3 · 2</p>

## Near-copies share most of their words.

<p data-id="pair">A = "the cat sat on the mat" · B = "the cat sat on a mat"</p>

<div data-id="minhash">$$ P\big[\min h(A) = \min h(B)\big] = J(A, B) $$</div>

<p class="inwords">In words: give every word a random number and keep each page's smallest. A and B share the smallest 5 times in 6. Keep 112 such numbers per page and compare the lists, not the pages: that is MinHash.</p>

Note: The smallest number over A ∪ B is equally likely to be any of the 6 words; if it is one of the 5 shared ones, both pages report the same minimum (CS336 L14). FineWeb and NaijaWeb keep 112 numbers per page, cut into 14 bands of 8; two pages are flagged as copies if one whole band matches, which at similarity 0.8 happens 92% of the time (FineWeb appendix). This is MinHash with locality-sensitive hashing (LSH). Broder 1997 is the original.

---

<p class="kicker">Step 3 · 3</p>

## In FineWeb, removing copies across all crawls did not help.

<img class="fig big" src="assets/papers/fw_fig4.png" alt="FineWeb Fig. 4: models trained on the data removed from the 2013-48 crawl beat models trained on the data kept">

<p class="shape">the oldest crawl after removing copies across 96 crawls · up = better test score · right = more tokens · the removed text (orange) beat the kept text (blue)</p>

Note: Penedo et al. 2024, Section 3.4 and Fig. 4. Removing copies across all 96 crawls left 4T tokens and gave "little improvement over a model trained on the non-deduplicated data". In the oldest crawl it removed 90% of the data, and "the data from it that was kept (10% of the original data) was actually of worse quality than the 90% of data that was removed". A page that survives in many crawls is likely good; what is unique to one old crawl is often junk. So FineWeb removes copies within each crawl only.

---

<p class="kicker">Step 3 · 4</p>

## For three small languages, removing copies across crawls helped most.

<img class="fig big" src="assets/papers/naija_fig2.png" alt="NaijaWeb Fig. 2: held-out bits per byte for no dedup, dedup within each snapshot and dedup across snapshots, 1 and 10 epochs">

<p class="shape">right panel, 10 passes over the data · blue, across crawls: 1.287 bits per byte · within each crawl 1.388 · none 1.393 · lower is better</p>

Note: NaijaWeb Section 5: 18 crawls, 404,726,188 tokens per version, a 134M-parameter model, 3 seeds. Bits per byte is your leaderboard unit. The opposite of FineWeb's answer, and both are right for their data: there is so little Hausa, Igbo and Yorùbá text that we train for ten epochs, and a page copied in 18 crawls is then seen 180 times. The model memorises the copies and its loss goes back up (orange and red curves turn up at the end). Test it on your data.

---

<!-- .slide: class="bigtable" -->

<p class="kicker">Step 3 · options</p>

## Removing copies means choosing a unit, a method and a scope.

| choice | options |
|---|---|
| unit | URL · page · paragraph · line · span of text |
| method | exact fingerprint · MinHash for near-copies |
| scope | within each crawl (FineWeb) · across crawls (Llama 3, NaijaWeb; RefinedWeb in 100 shards) |
| afterwards | keep one copy · keep the count and repeat popular pages (FineWeb-2) |

<p class="shape">Lee et al. remove repeated spans of 50+ tokens · Llama 3 removes lines seen more than 6 times in 30 million pages</p>

Note: Exact span dedup: Lee et al. 2021 and RefinedWeb sort all suffixes of the corpus so repeats sit next to each other (a suffix array); it cuts holes in documents. CCNet hashed paragraphs; C4 removed repeated three-sentence spans. Llama 3: URL, page and line level, global MinHash, lines seen more than 6 times in each bucket of 30M documents (Section 3.1.1). Skip if short. NaijaWeb removes lines repeated on 3+ pages of one site. FineWeb-2 "rehydration": repeat a page more often the larger its copy cluster was. GPT-3 also used MinHash (Brown et al. 2020, Appendix A).

---

<p class="kicker">Step 4</p>

## Score the quality.

<img class="fig wide" src="figures/06_t_pipe5.png" alt="pipeline with the quality score box current">

Note: Rules catch what is broken. They cannot tell a good article from a bad one. For that, labs train a classifier: a model that reads a page and returns a score for "good".

---

<p class="kicker">Step 4 · 1</p>

## FineWeb-Edu: a big model grades, a small model copies the grades.

<img class="fig wide" src="figures/06_t_edu.png" alt="460,000 pages, Llama-3-70B grades 0 to 5, a small classifier learns the grades, it grades all 15T tokens and keeps 3 and up: 1.3T tokens">

<p class="shape">running the 70B model on 15T tokens would cost too much · its grades on 460,000 pages are enough</p>

Note: Penedo et al. 2024, Section 4. Llama-3-70B-Instruct scored 460,000 pages for educational value, 0 to 5, with an additive prompt (one point per criterion, aimed at school level). A small model (a linear layer on top of a sentence embedding model, Snowflake-arctic-embed-m) learned the scores. Threshold 3 kept 1.3T of the 15T tokens, under 10%. Scoring all of FineWeb took 6,000 H100 GPU-hours.

---

<p class="kicker">Step 4 · 2</p>

## FineWeb-Edu reaches in 38B tokens what the next best reaches in 300B.

<img class="fig big" src="assets/papers/fw_fig11.png" alt="FineWeb Fig. 11: MMLU accuracy against training tokens for FineWeb-Edu, FineWeb and Matrix">

<p class="shape">MMLU: multiple-choice exam questions, % correct · up = better · right = more tokens read</p>

Note: Penedo et al. 2024, Fig. 11: "FineWeb-Edu achieves a 33.6% accuracy on the MMLU benchmark at only 38 billion tokens, significantly outperforming Matrix (second best on the metric), which reaches similar accuracy at 300 billion tokens." At 350B tokens: MMLU 33% to 37%, ARC 46% to 57% (Section 4). The catch: the gain is largest on school-knowledge tests, which is what the grader was asked to look for. The dataset is browsable on Hugging Face, with a score per row.

---

<p class="kicker">Step 4 · 3</p>

## For Hausa, Igbo and Yorùbá, we asked people.

<img class="fig shot" src="assets/papers/naija_tool.png" alt="the NaijaWeb annotation tool: codebook on the left, a Hausa news document, four keys">

<p class="shape">four keys: right language, good · right language, bad · wrong language · not language</p>

Note: NaijaWeb Section 4 and Appendix E. Three paid annotators per language, trained and quizzed first. 1,901 training labels; 180 test documents labelled by all three. A fine-tuned AfroXLMR (a small multilingual model) agrees with the majority on 81.1% of test documents, against 61.7% for keeping everything. For a small language there is no 70B model whose judgement you can borrow, so the "good" examples come from people. Result: after one pass over the data the classifier's pick beat a random sample of the same size on 9 of 12 test sets; after ten passes it was close: 5 wins, 3 losses, 4 ties (Table 2, 5 seeds). With enough passes, a random sample nearly catches up.

---

<!-- .slide: class="bigtable" -->

<p class="kicker">Step 4 · options</p>

## A quality classifier learns "good" from examples you choose.

| who | the "good" examples | model size |
|---|---|---|
| CCNet, 2019 | Wikipedia | a tiny word-count model |
| GPT-3, 2020 | WebText, Wikipedia, books | tiny |
| Llama 3, 2024 | pages Wikipedia links to; Llama 2's grades | tiny; small |
| DCLM, 2024 | instruction answers, r/ExplainLikeImFive | tiny, keeps the top 10% |
| FineWeb-Edu, 2024 | Llama 3 70B's grades | small |
| Nemotron-CC, 2024 | DCLM's, plus two on other LLMs' grades | three, highest wins |
| NaijaWeb, 2026 | native speakers' labels | small |

<p class="shape">the examples decide what the model becomes · tiny = fastText-sized, millions of pages per CPU-hour</p>

Note: CCNet (Wenzek et al. 2019): an n-gram model trained on Wikipedia; pages it finds likely (low perplexity, lecture 1's surprise) are kept. GPT-3 (Brown et al. 2020, Section 2.2): a logistic regression with raw Common Crawl as the "bad" class. Llama 3 (Dubey et al. 2024, Section 3.1.1): "fasttext trained to recognize if a given text would be referenced by Wikipedia, as well as more compute-intensive Roberta-based classifiers trained on Llama 2 predictions". DCLM (Li et al. 2024): fastText with OpenHermes-2.5 and top r/ExplainLikeImFive posts as "good"; it beat every other filter they tried. Nemotron-CC: DCLM's fastText plus two FineWeb-Edu-style models trained on grades from Mistral 8x22B and Nemotron-340B (Su et al. 2024, Section 2.2).

---

<!-- .slide: class="divider" data-background-image="assets/babbage.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">A closer look</p>

## Each filter has side effects.
</div>

Note: Optional block, about 8 minutes. If time is short, skip to Step 5. This is the paper to pull up and walk through live if there is time.

---

<p class="kicker">A closer look · May 2023</p>

## A Pretrainer's Guide to Training Data.

<img class="fig paper" src="assets/papers/longpre2023_abstract.png" alt="Title and abstract of Longpre et al. 2023, A Pretrainer's Guide to Training Data">

Note: Longpre, Yauney, Reif, Lee, Roberts, Zoph, Zhou, Wei, Robinson, Mimno, Ippolito; MIT, Cornell, Google, OpenAI; arXiv 2305.13169, NAACL 2024. 28 models of 1.5B parameters, each pretrained on a differently filtered version of C4 or the Pile, then fine-tuned and tested: change the data, keep everything else. Four knobs: the year of the crawl, a quality filter (the classifier PaLM used), a toxicity filter (Google's Perspective API), and which sources. One run per setting (Section 8).

---

<p class="kicker">A closer look · 2</p>

## Quality filtering helps on average, and hurts books most.

<img class="fig big" src="assets/papers/longpre_fig6.png" alt="Longpre et al. Fig. 6: change in QA score per domain for each quality-filter threshold">

<p class="shape">rows: filter threshold T and how much text is kept · columns: question-answering topics · cells: change in score · blue = better</p>

Note: Fig. 6. Keeping 91%: +2.5 on average, +6.1 biomedical, +6.4 academic, −2.2 books. Keeping 46%: still +0.7 on average, but less than keeping 91%, and −6.7 on books. Throwing away the best text instead (the "inverse" row): −3.1. Books score as high quality and still lose: the quality score of a domain does not predict who gains.

---

<p class="kicker">A closer look · 3</p>

## The quality filter also made the model more toxic.

<img class="fig big" src="assets/papers/longpre_fig5.png" alt="Longpre et al. Fig. 5: toxicity identification against toxic generation for each toxicity and quality filter threshold">

<p class="shape">across: how toxic the model's output is · up: how well it recognises toxicity · toxic = insults, threats, slurs, as scored by a classifier</p>

Note: Fig. 5, right panel (the left panel, not shown, is the toxicity filter: the model says fewer toxic things and gets worse at recognising them). The quality filter raised both. Their advice: in pretraining, favour the ability to recognise toxicity, and deal with what the model says in post-training (lectures 10 and 11). Also in the paper: removing Common Crawl from the Pile hurt more than removing any other source (Fig. 8), and a model pretrained on 2013 data does worse on 2022 tasks even after fine-tuning (Section 4).

---

<p class="kicker">Step 5</p>

## Rewrite.

<img class="fig wide" src="figures/06_t_pipe6.png" alt="pipeline with the rewrite box current">

Note: Filtering keeps the good part and throws the rest away. FineWeb-Edu and DCLM keep about 10%. For a long training run you then run out of text. The newest block keeps more and has an LLM rewrite it.

---

<p class="kicker">Step 5 · 1 · December 2024</p>

## Nemotron-CC.

<img class="fig paper" src="assets/papers/su2024_abstract.png" alt="Title and abstract of Su et al. 2024, Nemotron-CC">

Note: Su, Kong, Lin et al., NVIDIA, arXiv 2412.02595. The abstract states the problem: FineWeb-Edu and DCLM gained "via aggressive model-based filtering, but at the cost of removing 90% of data". Their answer: three classifiers instead of one, every page sorted into 5 quality tiers, softer rules for the good tiers, and an LLM that rewrites the lowest and the highest tier (Fig. 3, Section 2).

---

<p class="kicker">Step 5 · 2</p>

## A page becomes a set of exam questions.

<img class="fig big" src="assets/papers/nem_qa.png" alt="Nemotron-CC Fig. 2: generated question-answer pairs about the SDGs and flossing">

<p class="shape">three classifiers sort every page into 5 quality tiers · an LLM rewrote 1.9T tokens of the lowest and highest</p>

Note: Su et al. 2024, Fig. 2. Mistral NeMo 12B, prompt (Appendix H): "Read the text, ask questions and answer them", in several forms (yes/no, open-ended, multiple choice, comparison, reading comprehension, problem solving); up to 8 questions. Ask the room: is this still pretraining? Same loss, same loop. The risks: the rewriter can add mistakes, and the corpus starts to sound like one model.

---

<!-- .slide: class="bigtable" -->

<p class="kicker">Step 5 · 3</p>

## With rewriting, an 8B model beat Llama 3.1 8B on MMLU.

| 8B model | tokens | MMLU |
|---|---|---|
| DCLM data | 1T | 53.4 |
| Nemotron-CC, high tiers | 1T | 59.0 |
| Llama 3.1 8B | 15T | 65.3 |
| Nemotron-CC in the mix | 15T | 70.3 |

<p class="shape">the 15T rows are not a controlled comparison: different mixes, 7.2T from Nemotron-CC</p>

Note: Su et al. 2024, Table 5 (1T tokens) and Table 6 (15T, NVIDIA's own evaluation of both models; Llama 3.1's data mix is not public). The full Nemotron-CC set ties DCLM at 1T (53.0 against 53.4) and has 4× as many unique real tokens, which is what matters on long runs. Rewriting the low tier alone gave +1.5 on the average score (Table 10).

---

<!-- .slide: class="bigtable" -->

<p class="kicker">Step 5 · options</p>

## Synthetic text: write it new, or rewrite what you have.

| option | what the LLM does | from |
|---|---|---|
| textbooks | writes lessons from a list of topics | phi-1 2023, Cosmopedia 2024 |
| rephrasing | rewrites a page as Wikipedia, or as Q&A | WRAP 2024 |
| rephrasing at scale | rewrites tiers of a whole crawl | Nemotron-CC 2024, BeyondWeb 2025 |
| translation | translates other languages into English | FineTranslations 2026 |

<p class="shape">rewriting keeps the facts of a real page · writing from scratch can repeat itself and invent</p>

Note: Skip if short; the photograph slide at the end has the same row. phi-1 (Gunasekar et al. 2023, "Textbooks Are All You Need"): GPT-3.5 wrote the synthetic textbooks and exercises, GPT-4 was used only to grade code. Cosmopedia (Hugging Face 2024): 25B tokens of Mixtral-written textbooks and posts. WRAP (Maini et al. 2024, "Rephrasing the Web"). BeyondWeb (DatologyAI 2025): rephrasing at trillion-token scale; small rephrasers of 1 to 3B are enough. FineTranslations: FineWeb-2 translated into English with Gemma 3 27B; NVIDIA did the same in Nemotron-CC v2.1.

---

<!-- .slide: class="divider" data-background-image="assets/semaphore.jpg" data-background-size="cover" data-background-position="top" -->

<div class="band">
<p class="kicker">Part 4</p>

## What to take home.
</div>

---

<!-- .slide: class="bigtable" -->

<p class="kicker">Take home · 1</p>

## Every block has a few options and a paper.

| block | options | one place to see it |
|---|---|---|
| extract | WET · trafilatura · resiliparse · jusText · custom | FineWeb |
| language | langdetect · CLD · fastText lid.176 · GlotLID | GlotLID |
| rules | C4 lines · Gopher · URL lists · per language | Gopher |
| copies | exact · MinHash · within or across crawls | Lee et al. |
| quality | a Wikipedia model · fastText · LLM grades · people | FineWeb-Edu |
| rewrite | textbooks · rephrasing · translation | Nemotron-CC |
| also | remove test text · mask e-mails · toxicity | Dolma |

<p class="shape">the usual order: extract, language, rules, copies · FineWeb runs more rules after the copies</p>

Note: The slide to photograph. Extraction options, with who used them: WET as it is (C4, CCNet), trafilatura (RefinedWeb, FineWeb), resiliparse (DCLM), jusText (The Pile; Nemotron-CC, because "Justext can yield more tokens": Su et al. 2024, Section 2.1), custom parsers that keep math and code (Llama 3; Nemotron-CC-Math renders pages with a text browser and has an LLM clean them). Each row is a block in datatrove or dolma. The "also" row: decontamination removes text that overlaps your test sets: GPT-3 checked 13-word overlap (Brown et al. 2020, Appendix C), NaijaWeb drops documents sharing a 13-word sequence with a held-out set (Section 5), Dolma drops documents with a paragraph that appears whole in an evaluation set (Soldaini et al. 2024, Appendix L); Lee et al. found over 4% of standard validation sets in training data. FineWeb masks e-mail and public IP addresses (Section 3.7). Toxicity: the Longpre et al. trade-off. Lecture 9 comes back to contamination.

---

<p class="kicker">Take home · 2</p>

## Four habits from every paper today.

- Read the pages you keep and the pages you drop.
- Test each block with two small models that differ in one choice.
- Keep what you removed, with the reason.
- Remove your test text from the training data.

Note: 1: Wolfe, "A Guide for Debugging LLM Training Data": inspection "should occur before we begin to train any models and should continue throughout the lifetime of model development". NaijaWeb found the machine-translated sites by reading. 2: FineWeb (Fig. 9: each step added only after it scored higher), DCLM, NaijaWeb; FineWeb and NaijaWeb got opposite answers on dedup, and both were right for their data. 3: datatrove's exclusion_writer. 4: the "also" row of the last slide. A fifth, from RedPajama-v2 and Nemotron-CC: prefer a score you can threshold later over a deletion you cannot undo.

---

<!-- .slide: class="title" -->

<div class="text">
<p class="kicker">Next week · 03 Dec</p>

# Data mixing

<p class="tagline">Which clean data, from which sources, how often, and in what order.</p>
<p class="kicker">Thursdays 15:15 · SR 127.11 · Leechgasse 34</p>
</div>
<div class="pic" style="background-image:url(assets/press.jpg)"></div>

---

<p class="kicker">Reading</p>

## Recommended reading.

<img class="sticker br sm" src="stickers/owl.png">

- Hugging Face, [FineWeb: decanting the web for the finest text data at scale](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1). Read this one if you read only one.
- Baack 2024, [Training Data for the Price of a Sandwich](https://www.mozillafoundation.org/en/research/library/generative-ai-training-data/common-crawl/). What Common Crawl is, and is not.
- Longpre et al. 2023, [A Pretrainer's Guide to Training Data](https://arxiv.org/abs/2305.13169). What each filter does to the model.
- Su et al. 2024, [Nemotron-CC](https://arxiv.org/abs/2412.02595). Classifier ensembles and rewriting.
- Stanford CS336, lectures [13](https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py) and [14](https://github.com/stanford-cs336/lectures/blob/main/lecture_14.py). Data, with code.
- [datatrove](https://github.com/huggingface/datatrove), examples/fineweb.py. The whole FineWeb recipe in one file.

Note: Optional: Rae et al. 2021 (Gopher), Appendix A, for the rules; Lee et al. 2021 for dedup; Penedo et al. 2023 (RefinedWeb); Kargaran et al. 2023 (GlotLID); Wolfe, "A Guide for Debugging LLM Training Data"; our NaijaWeb paper, when it is out. Baack also as FAccT 2024, "A Critical Analysis of the Largest Source for Generative AI Training Data: Common Crawl".
