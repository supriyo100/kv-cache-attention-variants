"""Publication 01: KV cache fundamentals. Every GPU figure is calculated by inference_lab."""

from __future__ import annotations

from theme import REPO, SERIES, SITE, C, arrow, box, document, page, svg, text

from inference_lab import kv_math as K

GUIDE = "01 KV Cache Fundamentals"
GIB, CTX = 2**30, 1024
M70, M8, GPU = K.LLAMA3_70B, K.LLAMA3_8B, K.H100_SXM  # Llama 3.1 has the same shapes as Llama 3

# Measured by notebooks/04_cached_vs_uncached_decoding on an AMD Ryzen 7 5800U (8 threads, PyTorch
# 2.13 CPU): 3.5M-parameter random model, 64-token prompt, medians of 3. (new tokens, no cache, cache)
MEASURED = [(64, 0.34, 0.16), (128, 0.80, 0.31), (256, 2.17, 0.70), (512, 7.52, 1.29)]


def facts() -> dict[str, float]:
    """The calculated numbers printed in the guide. tests/test_publications.py checks them."""
    long_req = K.kv_cache_bytes(M70, 128 * CTX)
    weights = K.weight_bytes(M70)
    bw = 8 * GPU.bandwidth_tbs * 1e12
    flops, _ = K.step_cost(M70, 10, 1, 128 * CTX)
    chat = K.kv_cache_bytes(M8, 8 * CTX)
    free = 80e9 - 16e9
    return {
        "weights_gb": weights / 1e9, "request_gb": long_req / 1e9, "request_gib": long_req / GIB,
        "budget_gb": 640 * 0.9 - weights / 1e9,
        "fits": K.max_concurrent_tokens(M70, GPU, 8) // (128 * CTX),
        "ms_weights": 1e3 * weights / bw, "ms_loaded": 1e3 * (weights + 10 * long_req) / bw,
        "ms_compute": 1e3 * flops / (8 * GPU.bf16_tflops * 1e12),
        "chat_gb": chat / 1e9, "max_8k": free // chat, "max_16k": free // (2 * chat),
        "safe_8k": K.max_concurrent_tokens(M8, GPU) // (8 * CTX),
        "safe_16k": K.max_concurrent_tokens(M8, GPU) // (16 * CTX),
    }


F = facts()


# --- diagrams -------------------------------------------------------------------------------------
def gpu_memory() -> str:
    x0, scale = 12, 920 / 640
    w, r = F["weights_gb"] * scale, F["request_gb"] * scale
    parts = [text(x0, 28, "8 × H100 = 640 GB of GPU memory", 26, "navy", bold=True),
             box(x0, 50, w, 120, "blue", "Weights", f"{F['weights_gb']:.0f} GB", solid=True)]
    for i in range(10):
        parts.append(box(x0 + w + i * r, 50, r - 4, 120, "purple", str(i + 1)))
    end = x0 + 640 * scale
    parts += [box(end - 64 * scale, 50, 64 * scale, 120, "line", "10%", "spare"),
              text(x0 + w + 5 * r, 206, f"Ten requests of 128K tokens, {F['request_gb']:.0f} GB each", 24, "purple", "middle", True),
              box(end - 64 * scale - r - 6, 232, r, 62, "orange", "11", dash=True),
              text(end - 64 * scale - r - 22, 272, "The eleventh has nowhere to go", 24, "orange", "end", True)]
    return svg(944, 306, "GPU memory holds the weights, ten 128K requests and a 10% reserve; the eleventh request does not fit", *parts)


def attention_flow() -> str:
    p = [box(6, 108, 150, 84, "blue", "Token", "vector x")]
    for i, (n, sub, col) in enumerate([("Query", "looks for", "blue"), ("Key", "is matched on", "purple"), ("Value", "hands over", "purple")]):
        y = 8 + i * 102
        p += [arrow(158, 150, 232, y + 41), box(236, y, 190, 82, col, n, sub)]
    p += [arrow(428, 49, 496, 88), arrow(428, 151, 496, 110), box(500, 48, 200, 100, "blue", "Score", "Q · K ÷ √d"),
          arrow(600, 150, 600, 198), box(500, 202, 200, 84, "blue", "Softmax", "sums to 1"),
          arrow(702, 244, 756, 214), f'<path d="M428 262L480 304H730L770 232" fill="none" stroke="{C["mute"]}" stroke-width="3" marker-end="url(#a-mute)"/>',
          box(760, 128, 176, 100, "green", "Output", "mix of values")]
    return svg(944, 316, "A token vector becomes a query, key and value; query times key gives scores, softmax turns them into weights, and the weights mix the values", *p)


def causal_mask() -> str:
    words, s = ["The", "cat", "sat", "down"], 58
    p = [text(126 + 2 * s, 24, "Keys and values from", 22, "mute", "middle")]
    for i, w in enumerate(words):
        p += [text(126 + i * s + s / 2, 54, w, 22, "ink", "middle"), text(112, 66 + i * s + 38, w, 22, "ink", "end")]
        for j in range(4):
            p.append(box(126 + j * s, 66 + i * s, s - 4, s - 4, "purple" if j <= i else "line", dash=j > i))
    return svg(400, 306, "Causal mask: each token reads itself and earlier tokens only", *p)


def with_without() -> str:
    s, p = 44, []
    for col, (title, color) in enumerate([("Without a cache", "orange"), ("With a cache", "green")]):
        x = 6 + col * 480
        p.append(text(x, 28, title, 28, color, bold=True))
        for step in range(4):
            y = 48 + step * 56
            p.append(text(x, y + 30, f"Step {step + 1}", 23, "mute"))
            for j in range(4 + step):
                new = col == 0 or step == 0 or j == 3 + step
                p.append(box(x + 86 + j * (s + 4), y, s, s, color if new else "purple", solid=new))
    p += [box(6, 284, 28, 28, "orange", solid=True), box(42, 284, 28, 28, "green", solid=True), text(82, 306, "K and V computed", 23),
          box(486, 284, 28, 28, "purple"), text(526, 306, "K and V read from the cache", 23)]
    return svg(944, 322, "Without a cache every step recomputes all keys and values; with a cache each step computes one and reads the rest", *p)


def lifecycle() -> str:
    p = [box(4, 40, 140, 96, "line", "Prompt", "S tokens"), arrow(146, 88, 186, 88),
         box(190, 24, 214, 128, "blue", "Prefill", "all tokens at once"), arrow(406, 88, 470, 88),
         text(438, 72, "fill", 22, "mute", "middle"), box(474, 24, 176, 128, "purple", "KV cache", "S, then S + 1…"),
         arrow(652, 66, 722, 66, "purple"), text(687, 52, "read", 22, "purple", "middle"),
         arrow(722, 112, 654, 112, "green"), text(690, 142, "add 1", 22, "green", "middle"),
         box(726, 24, 210, 128, "green", "Decode", "one token a step"),
         f'<line x1="4" y1="226" x2="936" y2="226" stroke="{C["mute"]}" stroke-width="3"/>']
    for x in (4, 404, 536, 668, 800, 932):
        p.append(f'<circle cx="{x if x > 4 else 12}" cy="226" r="8" fill="{C["blue"] if x == 4 else C["green"]}"/>')
    p += [text(208, 210, "TTFT", 26, "blue", "middle", True), text(208, 260, "wait for the first token", 23, "ink", "middle")]
    p += [text(x, 210, "ITL", 26, "green", "middle", True) for x in (470, 602, 734, 866)]
    p.append(text(668, 260, "gap before each later token", 23, "ink", "middle"))
    return svg(944, 276, "Prefill fills the cache and sets time to first token; decode reads the cache, adds one entry per step and sets inter-token latency", *p)


def growth() -> str:
    ctx, p = [8, 16, 32, 64, 128], [f'<line x1="10" y1="290" x2="934" y2="290" stroke="{C["mute"]}" stroke-width="2"/>']
    for i, c in enumerate(ctx):
        x = 34 + i * 184
        for dx, m, col in ((0, M8, "blue"), (72, M70, "purple")):
            v = K.kv_cache_bytes(m, c * CTX) / GIB
            h = v * 5.6
            p += [f'<rect x="{x + dx}" y="{290 - h:g}" width="64" height="{h:g}" fill="{C[col]}"/>',
                  text(x + dx + 32, 280 - h, f"{v:g}", 24, col, "middle", True)]
        p.append(text(x + 68, 322, f"{c}K", 24, "ink", "middle"))
    p += [box(20, 14, 24, 24, "purple", solid=True), text(54, 35, "Llama 3.1 70B", 24), box(240, 14, 24, 24, "blue", solid=True),
          text(274, 35, "Llama 3.1 8B", 24), text(20, 72, "GiB for one request, 16-bit cache", 24, "mute")]
    return svg(944, 334, "KV cache per request doubles with context: Llama 3.1 70B goes from 2.5 GiB at 8K to 40 GiB at 128K, the 8B model from 1 to 16 GiB", *p)


def two_limits() -> str:
    scale, p = 660 / F["ms_loaded"], []
    rows = [("Weights only", [("blue", F["ms_weights"])], F["ms_weights"]),
            ("+ ten 128K caches", [("blue", F["ms_weights"]), ("purple", F["ms_loaded"] - F["ms_weights"])], F["ms_loaded"]),
            ("Arithmetic", [("green", F["ms_compute"])], F["ms_compute"])]
    for i, (name, bars, total) in enumerate(rows):
        y, x = 12 + i * 72, 226
        p.append(text(214, y + 35, name, 24, "ink", "end"))
        for col, v in bars:
            p.append(f'<rect x="{x:g}" y="{y}" width="{v * scale:g}" height="50" fill="{C[col]}"/>')
            x += v * scale
        inside = i == 1
        p.append(text(x - 14 if inside else x + 12, y + 35, f"{total:.1f} ms", 26, "#fff" if inside else "navy", "end" if inside else "start", True))
    return svg(944, 222, "One decode step on eight H100s: 5.3 ms to read the weights, 21.3 ms with ten 128K caches, 0.6 ms of arithmetic", *p)


def budget() -> str:
    s = 920 / 80
    p = [box(12, 40, 16 * s, 96, "blue", "Weights", "16 GB", solid=True),
         box(12 + 16 * s, 40, 56 * s, 96, "purple", f"KV cache: {F['safe_8k']:.0f} requests × {F['chat_gb']:.2f} GB", "56 GB"),
         box(12 + 72 * s, 40, 8 * s, 96, "orange", "8 GB", size=24), text(932, 26, "held back", 23, "orange", "end", True),
         text(12, 26, "One 80 GB GPU", 24, "navy", bold=True)]
    return svg(944, 146, "An 80 GB GPU split into 16 GB of weights, 56 GB for the cache and 8 GB held back", *p)


def generation_loop() -> str:
    """Tokens go through every layer; each layer keeps its own K and V; the new token goes round again."""
    p = [box(4, 84, 128, 84, "line", "Tokens", "so far"), arrow(134, 126, 162, 126),
         box(166, 84, 128, 84, "blue", "Embed", "to vectors"), arrow(296, 126, 324, 126),
         arrow(452, 126, 480, 126), arrow(608, 126, 636, 126), text(657, 134, "…", 34, "mute", "middle"), arrow(676, 126, 700, 126),
         arrow(806, 126, 832, 126), box(836, 84, 104, 84, "green", "Next", "token"),
         f'<path d="M888 82V34H68V80" fill="none" stroke="{C["green"]}" stroke-width="3" marker-end="url(#a-green)"/>',
         text(478, 24, "add the new token to the text and repeat", 24, "green", "middle", True)]
    for x, w, name in ((328, 122, "Layer 1"), (484, 122, "Layer 2"), (704, 100, "Layer L")):
        c = x + w / 2
        p += [box(x, 84, w, 84, "blue", name, size=24), arrow(c, 170, c, 222, "purple"), box(x, 226, w, 58, "purple", "K, V", size=24)]
    p += [text(657, 264, "…", 34, "purple", "middle"), text(312, 250, "KV cache:", 24, "purple", "end", True),
          text(312, 280, "one pair per token, per layer", 22, "purple", "end")]
    return svg(944, 296, "Tokens are embedded and pass through every layer; each layer stores a key and value per token; the next token is added to the text and the loop repeats", *p)


def heads_compared() -> str:
    p, s = [], 21
    kinds = [("MHA", "mha", 8, "one K/V each"), ("GQA", "gqa", 2, "groups share"), ("MQA", "mqa", 1, "all share one"), ("MLA", "mla", 0, "one summary")]
    for i, (name, key, kv, sub) in enumerate(kinds):
        x, y = 10 + i * 238, 96
        mid = x + 4 * (s + 3)
        p += [text(mid, 28, name, 28, "navy", "middle", True), text(mid, 58, sub, 23, "mute", "middle")]
        for q in range(8):
            qx = x + q * (s + 3) + s / 2
            g = q // (8 // kv) if kv else 0
            kx = x + (g + 0.5) * (8 / (kv or 1)) * (s + 3) - 1.5
            p += [f'<line x1="{qx:g}" y1="{y + s}" x2="{kx:g}" y2="{y + 66}" stroke="{C["line"]}" stroke-width="2"/>',
                  f'<rect x="{x + q * (s + 3)}" y="{y}" width="{s}" height="{s}" rx="3" fill="{C["blue"]}"/>']
        if kv:
            for g in range(kv):
                kx = x + (g + 0.5) * (8 / kv) * (s + 3) - 1.5
                p.append(f'<rect x="{kx - s / 2:g}" y="{y + 66}" width="{s}" height="38" rx="3" fill="{C["purple"]}"/>')
        else:
            p.append(f'<rect x="{mid - 44}" y="{y + 66}" width="85" height="24" rx="3" fill="{C["green"]}"/>')
        p.append(text(mid, 246, f"{K.kv_bytes_per_token_variant(M70, key) / 1024:,.0f} KiB", 28, "green" if key == "mla" else "purple", "middle", True))
    p.append(text(10, 288, "Per token, for a model with the shape of Llama 3.1 70B, which uses GQA", 23, "mute"))
    return svg(960, 300, "Eight query heads over eight, two or one key/value heads, or one latent summary: 2,560, 320, 40 and 90 KiB per token on the Llama 3.1 70B shape", *p)


DIAGRAMS = {"generation-loop": generation_loop, "heads-compared": heads_compared, "gpu-memory": gpu_memory, "attention-flow": attention_flow, "causal-mask": causal_mask,
            "with-without-cache": with_without, "prefill-decode": lifecycle, "context-growth": growth,
            "capacity-bandwidth": two_limits, "memory-budget": budget}


# --- pages ----------------------------------------------------------------------------------------
COVER_CSS = f"""
.cover{{padding:0}} .cover .bleed{{position:absolute}}
.cover .top{{left:0;top:0;width:1080px;height:560px;background:{C['navy']}}}
.cover .series{{position:absolute;left:68px;top:54px;color:#fff;font-size:28px;font-weight:700}}
.cover .series span{{display:block;font-weight:400;font-size:24px;color:#c4d1f2}}
.cover .no{{position:absolute;right:68px;top:44px;color:#ffb35c;font-size:64px;font-weight:800;line-height:1}}
.cover h1{{position:absolute;left:68px;top:596px;width:944px;font-size:73px;line-height:1.05;letter-spacing:-2.2px}}
.cover .subt{{position:absolute;left:68px;top:850px;width:900px;font-size:30px;color:{C['mute']};line-height:1.35}}
.cover .topics{{position:absolute;left:68px;top:966px;width:944px;display:grid;grid-template-columns:1fr 1fr;gap:4px 40px;font-size:27px}}
.cover .topics div{{border-top:2px solid {C['line']};padding:9px 0}}
.cover .count{{position:absolute;left:68px;top:1184px;font-size:27px;color:{C['orange']};font-weight:700}}
.cover .who{{position:absolute;left:68px;right:68px;top:1242px;display:flex;justify-content:space-between;align-items:baseline;font-size:25px}}
.cover .who b{{font-size:31px}}
"""


def cover() -> str:
    """Bars of cache cells grow request by request until they pass the memory line."""
    cells = []
    for i in range(12):
        n = i + 1
        for j in range(n):
            over = j >= 9
            cells.append(f'<rect x="{68 + i * 79}" y="{484 - j * 30}" width="69" height="24" rx="3" '
                         f'fill="{"#ff9a3d" if over else "#8f63ea"}" opacity="{1 if over else 0.45 + 0.05 * i:g}"/>')
    art = (f'<svg class="bleed" style="left:0;top:0;margin:0" width="1080" height="560" viewBox="0 0 1080 560" font-family="Segoe UI,Arial">'
           f'{"".join(cells)}<line x1="68" y1="238" x2="1012" y2="238" stroke="#ffb35c" stroke-width="3" stroke-dasharray="12 9"/>'
           f'{text(68, 222, "GPU memory limit", 25, "#ffb35c", bold=True)}{text(68, 540, "Cache grows with every token and every request", 24, "#c4d1f2")}</svg>')
    topics = ["Q, K, V and causal attention", "Prefill and decode", "The memory formula, derived", "Why KV heads matter (GQA)",
              "Capacity and bandwidth limits", "Sizing, and where fixes act"]
    return (f'<section class="page cover"><div class="top bleed"></div>{art}'
            f'<div class="series">{SERIES}<span>Understanding, Implementing &amp; Optimizing LLM Systems</span></div><div class="no">01</div>'
            f"<h1>Why LLM Inference Runs Out of GPU Memory: Understanding the KV Cache</h1>"
            f'<div class="subt">From Transformer Attention to Autoregressive Decoding, Memory Growth and GPU Bandwidth</div>'
            f'<div class="topics">{"".join(f"<div>{t}</div>" for t in topics)}</div>'
            f'<div class="count">10 sections · 10 diagrams · 1 worked deployment problem · 3 notebooks</div>'
            f'<div class="who"><b>Supriyo Chakraborty</b><a href="https://github.com/supriyo100">github.com/supriyo100</a></div></section>')


def pages() -> list[str]:
    grid = ""
    for batch in (1, 4, 16, 64):
        row = ""
        for c in (8, 32, 128):
            b = K.kv_cache_bytes(M70, batch * c * CTX)
            row += f'<td class="{"o" if b / 1e9 > F["budget_gb"] else ""}">{b / GIB:,g} GiB</td>'
        grid += f"<tr><td>{batch} request{'s' if batch > 1 else ''}</td>{row}</tr>"
    slow, fast = MEASURED[-1][1:]
    body = [
        ("1 · Introduction", "The model loads. Then users arrive.", f"""
<p>Llama 3.1 70B needs <b>{F['weights_gb']:.0f} GB</b> for its weights in 16-bit form. A server with eight H100 GPUs has 640 GB, so it loads with plenty of room.</p>
<p>Then people send long documents. The first few work. Around the eleventh, the server is full, and the model hasn’t changed.</p>{gpu_memory()}
<p>What grew is the <b class="p">KV cache</b>: the notes a model keeps on every token of every active request.</p>
<div class="cols"><div class="card"><h3>Weights</h3>A fixed cost. Loaded once and shared by every request.</div>
<div class="card purple"><h3>KV cache</h3>A running cost. Grows with each token and is normally freed when the request ends.</div></div>
<div class="note"><b>“Does the model fit?” is half the question.</b> The other half is how many users fit beside it, and how much text each one brings. On this server, four 128K requests already need more memory than the weights.</div>
<p class="src">Calculated from model shapes and datasheet memory, with 10% held back.</p>"""),
        ("2 · Attention fundamentals", "One token at a time", f"""
<p>An LLM doesn’t write a whole answer at once. It predicts one token, adds it to the text, and predicts again. This is <b>autoregressive</b> generation.</p>
<p>Ask it to “explain how large language models work” and it might produce “Transformers”, then “use”, then “attention”, until it decides to stop.</p>{generation_loop()}
<p>A <b>token</b> is a word or part of a word. An <b>embedding</b> is the vector that represents it. In each layer, attention collects information from the tokens before it.</p>
<div class="cols"><div class="card"><h3>What repeats</h3>Every new token needs information about all the earlier ones, in every layer.</div>
<div class="card purple"><h3>What gets kept</h3>Each layer saves a key and a value for every token. Together, they are the KV cache.</div></div>
<h2>A real request is mostly prompt</h2>
<p>A 1,000-token system prompt, a 10,000-token document and a 100-token question make 11,100 tokens. On Llama 3.1 70B that is already <b class="o">{11100 * K.kv_bytes_per_token(M70) / GIB:.1f} GiB</b> of cache, before the first word of the answer.</p>
<div class="note"><b>Long prompts and long answers both count.</b> The cache holds every token in the conversation so far.</div>"""),
        ("2 · Attention fundamentals", "Three vectors per token", f"""
<p>In every layer, learned matrices project a token’s vector three ways. The <b class="bl">query</b> asks “what am I looking for?”, the <b class="p">key</b> says “what do I contain?”, and the <b class="p">value</b> is what the token passes on.</p>{attention_flow()}
<div class="formula">Attention(Q, K, V) = softmax(Q Kᵀ ÷ √d) V</div>
<p>The query is compared with each key. Better matches get larger weights, and the weights mix the values. Dividing by √d, where d is the key length, keeps scores in a range softmax handles well.</p>
<div style="display:grid;grid-template-columns:400px 1fr;gap:34px;align-items:center">{causal_mask()}<div><h2 style="margin-top:0">Causal attention only looks back</h2>
<p>A token reads itself and earlier tokens, never later ones. The dashed cells are masked out.</p>
<p>So new text can’t change an old token’s key or value. <b class="p">Once computed, they stay correct.</b></p></div></div>"""),
        ("3 · Without and with a cache", "Compute once, read many times", f"""
<p>An LLM writes one token at a time. Without a cache it reprocesses the whole text at each step. With one, it computes K and V for the new token, appends them, and reads the rest.</p>{with_without()}
<pre>K = V = np.empty((0, d))
for x in X:                       <i># one new token at a time</i>
    K = np.vstack([K, x @ Wk])    <i># append its key</i>
    V = np.vstack([V, x @ Wv])    <i># append its value</i>
    y = softmax(K @ (x @ Wq) / np.sqrt(d)) @ V</pre>
<div class="cols"><div class="card green"><h3>Work, by counting</h3>1,000-token prompt and answer: 1,499,500 K/V pairs per layer fall to 1,999. <b class="g">750× fewer.</b></div>
<div class="card green"><h3>Time, measured on a CPU</h3>512 new tokens on a tiny test model: {slow} s falls to {fast} s. <b class="g">{slow / fast:.1f}× faster,</b> same tokens.</div></div>
<div class="note"><b>What a cache doesn’t remove:</b> each new token still reads every stored key and value. That cost returns in section 6.</div>
<p class="src">Measured in notebook 04 on an AMD Ryzen 7 5800U. It is not a GPU result.</p>"""),
        ("4 · Prefill and decode", "One request, two phases", f"""{lifecycle()}
<div class="cols"><div class="card"><h3>Prefill reads the prompt</h3>All tokens go through together, fill the cache and give the first new token. Usually limited by <b class="bl">compute</b>.</div>
<div class="card green"><h3>Decode writes the answer</h3>One token per step. It reads the whole cache and adds one entry. Often limited by <b class="g">memory bandwidth</b>.</div></div>
<h2>Tensor shapes in one layer of Llama 3.1 8B</h2>
<table><tr><th>1,000-token prompt</th><th>Prefill</th><th>First decode step</th></tr>
<tr><td>Query</td><td><code>(1, 32, 1000, 128)</code></td><td><code>(1, 32, 1, 128)</code></td></tr>
<tr><td>New key, and new value</td><td><code>(1, 8, 1000, 128)</code></td><td><code>(1, 8, 1, 128)</code></td></tr>
<tr><td>Cached key, and value</td><td><code>(1, 8, 1000, 128)</code></td><td class="p"><code>(1, 8, 1001, 128)</code></td></tr></table>
<p class="src">Order: batch, heads, tokens, head size.</p>
<p>The query is used once and dropped, so only K and V are stored. The 32 query heads share 8 key/value heads, which matters in section 5.</p>
<p><b>Time to First Token (TTFT)</b> is queueing plus prefill, so long prompts raise it. <b>Inter-Token Latency (ITL)</b> is the gap between later tokens, so a large cache raises it.</p>"""),
        ("5 · Memory mathematics", "Seven numbers give you the size", """
<div class="formula">KV bytes = 2 × B × S × L × H × D × P</div>
<table><tr><th></th><th>Meaning</th><th>Where it comes from</th></tr>
<tr><td><b class="p">2</b></td><td>One key and one value</td><td>Always 2</td></tr>
<tr><td><b class="o">B</b></td><td>Requests running at once</td><td>Your traffic</td></tr>
<tr><td><b class="o">S</b></td><td>Tokens per request</td><td>Prompt plus answer so far</td></tr>
<tr><td><b class="bl">L</b></td><td>Layers</td><td><code>num_hidden_layers</code></td></tr>
<tr><td><b class="bl">H</b></td><td>Key/value heads per layer</td><td><code>num_key_value_heads</code></td></tr>
<tr><td><b class="bl">D</b></td><td>Numbers per head</td><td>Often hidden size ÷ query heads</td></tr>
<tr><td><b class="g">P</b></td><td>Bytes per number</td><td>16-bit = 2, 8-bit = 1</td></tr></table>
<p><b>Why it works:</b> one head stores D numbers for the key and D for the value. Multiply by heads, layers and bytes to get one token, then by tokens and requests.</p>
<table><tr><th>Worked examples</th><th>One token</th><th>128K request</th></tr>
<tr><td>Llama 3.1 70B</td><td>2 × 80 × 8 × 128 × 2 = <b>320 KiB</b></td><td><b class="o">40 GiB</b></td></tr>
<tr><td>Llama 3.1 8B</td><td>2 × 32 × 8 × 128 × 2 = <b>128 KiB</b></td><td><b class="o">16 GiB</b></td></tr></table>
<div class="note"><b>Count key/value heads, not query heads.</b> In the 70B model, 64 query heads share 8 key/value heads. This is grouped-query attention (GQA). Using 64 would give 320 GiB, eight times too much.</div>"""),
        ("5 · Memory mathematics", "Double the text, double the memory", f"""{growth()}
<p>The cache grows in a straight line with context length. Requests multiply it again, as this table for <b>Llama 3.1 70B</b> shows:</p>
<table class="num"><tr><th>Running at once</th><th>8K each</th><th>32K each</th><th>128K each</th></tr>{grid}</table>
<p><b class="o">Orange</b> is more than eight H100s can hold after the weights and a 10% reserve, about {F['budget_gb']:.0f} GB.</p>
<div class="cols"><div class="card orange"><h3>Same total, same cost</h3>Sixteen 8K chats use as much cache as four 32K documents: 40 GiB. Count total tokens, not users.</div>
<div class="card green"><h3>Size for real lengths</h3>Plan from the lengths your users send. Budgeting the maximum for all leaves space idle.</div></div>
<p class="src">Calculated, 16-bit cache. Llama 3 8B has the same cache size per token as Llama 3.1 8B, but its context stops at 8K.</p>"""),
        ("6 · GPU memory and bandwidth", "Two limits, two different problems", f"""
<p>In a simple model of decode, every step reads the weights once and the cache of every active request. Eight H100s read at most 26.8 TB per second. One step for Llama 3.1 70B then takes at least:</p>{two_limits()}
<p>With ten long requests running, every user’s next token takes <b class="o">four times longer</b>. The arithmetic needs only {F['ms_compute']:.1f} ms, so a GPU with more compute and the same memory speed wouldn’t help.</p>
<table><tr><th></th><th>Capacity limit</th><th>Bandwidth limit</th></tr>
<tr><td><b>Cause</b></td><td>The cache doesn’t fit</td><td>It fits, but reading it is slow</td></tr>
<tr><td><b>Symptom</b></td><td>Requests wait or get evicted</td><td>ITL rises with context or batch</td></tr>
<tr><td><b>Measure</b></td><td>Peak KV memory</td><td>ITL as the cache grows</td></tr>
<tr><td><b>GPU spec</b></td><td>GB of GPU memory</td><td>TB per second</td></tr>
<tr><td><b>Can help</b></td><td>Paging, offloading</td><td>Smaller batches, fewer KV bytes read</td></tr></table>
<div class="good"><b>Find out which limit you have before choosing a fix.</b> Paging makes room but reads the same bytes. An 8-bit cache helps both, if quality holds up.</div>
<p class="src">Calculated from datasheet peaks: 3.35 TB/s and 989 TFLOP/s (dense, 16-bit) per GPU. Real steps are slower.</p>"""),
        ("7 · Engineering scenario", "How many users fit on one GPU?", f"""
<p>You serve <b>Llama 3.1 8B</b> on one 80 GB GPU. The weights take 16 GB. Each request may use 8K tokens. Try it before reading on.</p>{budget()}
<p><b class="bl">1. Memory per request.</b> 128 KiB × 8,192 tokens = 1 GiB, or {F['chat_gb']:.2f} GB.</p>
<p><b class="bl">2. The ceiling.</b> 80 − 16 = 64 GB free. 64 ÷ {F['chat_gb']:.3f} = <b class="o">{F['max_8k']:.0f} requests</b>. The tempting answer, 64, mixes GB with GiB.</p>
<p><b class="bl">3. The overhead.</b> The engine needs working buffers, and memory is handed out in blocks that aren’t always full. Holding back 10% leaves 56 GB, or <b class="o">{F['safe_8k']:.0f} requests</b>.</p>
<p><b class="bl">4. Double the context to 16K.</b> Each request needs 2 GiB, so the count halves: <b class="o">{F['max_16k']:.0f}</b> at most, <b class="o">{F['safe_16k']:.0f}</b> with the reserve.</p>
<h2>5. Ask these before you deploy</h2>
<ul><li>How many bytes does one token need? Check for GQA, MQA or MLA.</li><li>How long are real prompts and answers, not only on average?</li>
<li>How many requests must run at once, and at what cache precision?</li><li>Does the engine support paging and prefix caching?</li>
<li>Under real load, what are peak memory, TTFT and ITL for the slowest 5%, and how often do requests wait or get evicted?</li></ul>
<div class="note"><b>The 10% is a planning guess, not a rule.</b> Your engine, version and settings decide the real figure.</div>"""),
        ("8 · Where optimization acts", "Each fix targets a different part", f"""
<p>Once you know the formula, the long list of techniques gets easier to sort. Some shrink one of its terms:</p>{heads_compared()}
<table><tr><th>Reduces</th><th>Technique</th><th>What to know</th></tr>
<tr><td><b class="bl">H</b> · KV heads</td><td>GQA, MQA</td><td>Built into the model</td></tr>
<tr><td><b class="bl">H × D</b> · stored size</td><td>MLA</td><td>Built into the model</td></tr>
<tr><td><b class="bl">L</b> · layers stored</td><td>Cross-layer sharing, YOCO</td><td>Built into the model</td></tr>
<tr><td><b class="o">S</b> · tokens kept</td><td>Sliding window, eviction</td><td>Dropped tokens are gone</td></tr>
<tr><td><b class="g">P</b> · bytes</td><td>FP8, INT8, 4-bit</td><td>Lossy, so check quality</td></tr></table>
<p>Others leave the formula alone and use the memory better. They keep every value exact:</p>
<table><tr><td><b>PagedAttention</b></td><td>Less reserved but empty space</td></tr>
<tr><td><b>Prefix caching</b></td><td>One stored copy of a shared prompt</td></tr>
<tr><td><b>CPU offloading</b></td><td>Moves idle caches off the GPU</td></tr></table>
<p class="src">MLA uses DeepSeek-V2’s ratios on this shape. The drawing shows 8 query heads; the real model has 64.</p>"""),
        ("9 and 10 · Practice and takeaways", "Now run it yourself", f"""
<table><tr><th>Notebook (runs on a CPU)</th><th>What you’ll do</th></tr>
<tr><td><a href="{REPO}/blob/main/notebooks/04_cached_vs_uncached_decoding.ipynb">04 Cached vs uncached</a></td><td>Build both, time them, vary context and batch</td></tr>
<tr><td><a href="{REPO}/blob/main/notebooks/05_kv_cache_memory_calculator.ipynb">05 Memory calculator</a></td><td>Size the cache for real models</td></tr>
<tr><td><a href="{REPO}/blob/main/notebooks/12_prefill_vs_decode.ipynb">12 Prefill vs decode</a></td><td>See which limit each phase hits</td></tr></table>
<h2>Key takeaways</h2>
<ol><li>The cache trades memory for computation. The output stays the same.</li><li>It grows with every token of every active request.</li>
<li>Count key/value heads, not query heads.</li><li>Capacity and bandwidth are separate limits with different fixes.</li><li>Calculate first, then measure on your own workload.</li></ol>
<h2>Sources</h2>
<ul class="src"><li>Vaswani et al., 2017. Attention Is All You Need. arXiv 1706.03762</li>
<li>Pope et al., 2022. Efficiently Scaling Transformer Inference. 2211.05102</li><li>Ainslie et al., 2023. GQA. 2305.13245</li>
<li>Kwon et al., 2023. PagedAttention and vLLM. 2309.06180</li><li>Llama Team, 2024. The Llama 3 Herd of Models. 2407.21783</li><li>NVIDIA: H100 datasheet; Mastering LLM Techniques: Inference Optimization</li></ul>
<div class="card purple" style="margin-top:22px"><h3>Next: 02 · Architectural KV Cache Optimization</h3>MHA vs MQA vs GQA vs MLA: can the model store less per token?</div>
<p style="margin-top:18px"><b>Article, code and calculators:</b><br><a href="{SITE}/publications/">supriyo100.github.io/kv-cache-attention-variants/publications</a></p>"""),
    ]
    total = len(body) + 1
    return [cover()] + [page(s, t, b, i, total, GUIDE) for i, (s, t, b) in enumerate(body, 2)]


def html() -> str:
    return document("Why LLM Inference Runs Out of GPU Memory: Understanding the KV Cache", pages(), COVER_CSS)
