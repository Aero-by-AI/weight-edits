<p align="center"><img src="docs/banner.svg" alt="weight-edits: small, portable, reversible changes to the weights of a language model" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-3a7bd5">
<img alt="only needs numpy" src="https://img.shields.io/badge/needs-numpy-5fd0ff">
<img alt="no training" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3.10 or newer" src="https://img.shields.io/badge/python-3.10%2B-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**weight-edits** changes the weights of a language model with small, portable, reversible edits. It is a numpy library: no PyTorch, no engine and no model required.

Every method returns a low-rank change, `dW = U V^T`, for one tensor. Changes are grouped in a **recipe**, a small `.npz` file that carries the fingerprint of the original weight and refuses to be applied to anything else. Whoever writes to the engine only has to add a matrix.

[What is inside](#what-is-inside) · [Results](#results-so-far) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Limits](#limits) · [Credits](#credits)

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. Here, for example, a *recipe* is a file of low-rank weight changes, and a *gate* is an edit that acts only on one topic. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Why

Published methods for editing weights usually come tied to one training framework, one model and one script. Here each one is a function that takes matrices and returns a matrix.

- **Portable:** a recipe is one small file, and any engine that can add a matrix can apply it.
- **Reversible:** applying a recipe gives you back the function that undoes it.
- **Hard to fool yourself:** one call makes a random edit of the same size, so you can see whether yours does anything special.

## What is inside

| Module | What it does |
|---|---|
| `directions` | Find the direction of a behavior from activations; measure how well it separates and whether it is just noise. |
| `edits` | Remove a direction, pick the neurons that write it, store one or many memories (ROME, MEMIT), change only a few neurons. |
| `conditional` | Edits that act only on a topic, written inside the weight: a proportional switch, and a gate built from a little-used neuron. |
| `quantize` | How much of an edit survives going back to Q8_0, BF16 or, through `ggml`, other GGML formats. |
| `loops` | Find where generated text starts repeating itself. |
| `checks` | What to look at after an edit: cost on copied text, new against unlocked ability, routing, completeness of the record. |
| `recipe` | The file format, the dose, and the random control of the same size. |
| `engine` | What each method needs from an engine, and safe apply and undo. |

Methods work on dense matrices; most also take one expert of a mixture-of-experts tensor (`expert=`).

## Results so far

Both come from one model, Qwen3.8 Flash-Next, on one machine. Treat them as a first look, not a benchmark.

### Changing one fact and leaving the neighbors alone

A gate (`conditional.gate`) was written into a single neuron of the last layer (shared expert) of the loaded model, to make it say that the capital of Australia is Darwin. It was built from 16 ways of asking and tested on questions it had never seen, mostly in Portuguese:

| | Original | With the gate | Random gate, same size |
|---|---|---|---|
| New ways of asking, answered "Darwin" | 0 of 12 | **11 of 12** | 0 of 12 |
| Nearby questions with the same answer as before | reference | 14 of 14 | 14 of 14 |
| Everyday questions with the same answer as before | reference | 16 of 16 | 16 of 16 |

The one that failed asked for a full sentence instead of just the name. Answers were compared over their first 10 to 20 tokens.

### A small edit can disappear in quantization

An edit is computed in full precision but has to live in the format of the file. The coarser the format, the more of a small edit is rounded away, so check with `quantize.kept` before you trust one.

<p align="center"><img src="docs/quantization.svg" alt="Bar chart: share of an edit kept in Q8_0, Q5_1 and Q4_K at four strengths" width="100%"></p>

As computed, the edit keeps 99% in Q8_0, 71% in Q5_1 and 31% in Q4_K. Rounding also adds noise, and at that strength the noise is larger than the edit itself in Q5_1 and Q4_K. The script is [`check_on_gguf.py`](check_on_gguf.py), which only reads the model file.

## Quick start

You need Python 3.10 or newer. Tested on Linux and Windows 11 with Python 3.14.

```
git clone https://github.com/Aero-by-AI/weight-edits
cd weight-edits
pip install -r requirements.txt
```

To use it in your own project, copy the `weight_edits` folder next to your code.

This example hides a direction in random data, finds it, removes it from a weight and undoes the edit:

```python
import numpy as np
from weight_edits import Recipe, directions, edits, engine

rng = np.random.default_rng(0)
W = rng.standard_normal((64, 128)).astype("f4")        # [output, input], y = W @ x
hidden = rng.standard_normal(64)
neg = rng.standard_normal((200, 64))                   # states without the behavior, one per row
pos = neg + 2 * hidden                                 # the same states with it

u, agreement = directions.pairs(pos, neg)
recipe = Recipe("demo", "remove_direction", [edits.remove_direction(W, u, tensor="blk.0.out")])
recipe.save("demo.npz")

model = engine.MemoryEngine({"blk.0.out": W.copy()})   # stand-in for a real engine
undo = engine.apply(model, Recipe.load("demo.npz"))
print(np.abs(u @ W).max(), "->", np.abs(u @ model.weight("blk.0.out")).max())
undo()
assert np.array_equal(model.weight("blk.0.out"), W)

control = recipe.random_control()                      # same size, random direction: compare against it
```

It prints about `2.34 -> 7.8e-08`: the direction is gone from the weight.

<details>
<summary><b>Plug in your engine</b></summary>

Write a class with `weight(tensor, expert=None)` and `put(tensor, matrix, expert=None)`. `engine.MemoryEngine` is the template. `engine.missing_for({"read", "write", ...})` lists, for each method, what your engine still lacks.
</details>

<details>
<summary><b>Run the tests</b></summary>

```
python test_weight_edits.py
```

27 tests on synthetic data; one compares with scipy and is skipped if scipy is missing.

`check_on_gguf.py` reads real tensors from a GGUF file and shows how much of an edit survives in each format. It needs the `gguf` package and a compiled `libggml-base`:

```
python check_on_gguf.py /path/to/libggml-base.so /path/to/model.gguf
```
</details>

## How it works

<p align="center"><img src="docs/how-it-works.svg" alt="Diagram: activations, direction, edit, recipe, engine, random control and checks" width="100%"></p>

1. Your engine gives the activations, one token per row, with and without the behavior.
2. The library finds the direction between the two groups and says whether it is stable or just noise.
3. An edit turns that direction into `dW` for one tensor, and the recipe stores it with the fingerprint of the weight.
4. Your engine adds the matrix. You compare with the random control, then keep it or undo it.

## Limits

- **It does not collect activations.** They come from your engine.
- **It does not promise that an edit helps.** Always compare with `recipe.random_control()` and with prompts that were not used to build the edit.
- **A small edit can vanish.** See [the chart above](#a-small-edit-can-disappear-in-quantization).

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**weight-edits** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). These parts are our own work:

| Tool | What it does |
| --- | --- |
| `recipe` | The portable edit file: fingerprint of the original weight, dose, and a random control of the same size. |
| `engine` | What each method needs from an engine, with safe apply and undo. |
| `edits.trigger_write` | Pushes the output toward a target, in proportion to how much the input points at a trigger. |
| `directions.separation`, `directions.stability` | Say whether a direction separates anything or is just noise. |
| `quantize.smallest_dose` | Finds the smallest dose that survives the format of the file. |
| `ggml` | Runs an edit through any GGML format, with the quantizer of GGML itself. |
| `check_on_gguf.py` | Checks the methods on the real tensors of a model, only reading the file. |
| The two results above | The gate test on Flash-Next and the quantization measurements. |

### The idea behind these tools

Editing the weights of a model in real time, directly in GPU memory while it runs, is the idea by Josué Iñaki Pico (Aero-by-AI) that started all of this. It became [live-weights](https://github.com/Aero-by-AI/live-weights). Other ideas of ours in that project, with the name each one has there:

- **Partial load:** send layers from VRAM to RAM and back while the model stays loaded, or start the engine from a skeleton, a copy of the model that is almost empty, and pull in only the weights you want.
- **Agent sandbox:** a closed place where the model studies and edits its own weights.
- **Validation:** plain code, not an AI, decides whether an edit made the model better.
- **Pulse:** fix a wrong answer with the smallest change it can find, starting where touching the model helps most.
- **Steering directions:** find the direction of a behavior and turn it on or off.
- **Targeted answer edit:** change one answer and measure how far the change spreads.
- **Persistent edits:** put the chosen edits back when the model reloads.
- **Expert pruning:** cut pieces of the model for as long as harder and harder sums stay exact.
- **Tensor names:** the model names its own parts, from what breaks when each one is zeroed.
- **State map:** every test adds to a map of the model, like charting a brain.
- **Activation trace:** follow each word through the layers and see which parts of the model a question used.
- **Debugger:** stop a running model at a layer, look at its state, change it and let it go on.

In progress, not published yet:

- **A language for weights:** a programming language that compiles straight into weight edits, applied while the model is loaded.
- **Layer rotation:** turn a whole layer to shorten the way to the answer. An experiment: so far it has not improved the model.
- **Live region search:** run [Heretic](https://github.com/p-e-w/heretic) (by p-e-w, AGPL-3.0) on a model that is already loaded, to find regions such as emotions. Running it live is our idea; Heretic is not ours.

### From others

Everything was rewritten in numpy; no third-party file was copied. We did not reproduce the numbers reported by the authors.

| Here | Idea from | License |
| --- | --- | --- |
| `directions.pairs`, `edits.few_neurons`, `loops` | Eppy-EpHard/AHA and weight-space-lp | MIT |
| `directions.protect`, `directions.remove_mean`, `conditional.switch` | rumination-gate | MIT |
| `conditional.gate`, `probe`, `threshold`, `constant`, `least_used` | kevinpl07/weight-patching | MIT |
| `edits.memories`, `edits.joint_memories` | ROME and MEMIT, seen in krexito/weight-space-index | Apache-2.0 |
| `edits.remove_direction`, `edits.neurons`, per-expert editing | an MIT edit seen in knowing-is-not-committing | Apache-2.0 |
| `checks.copy_classes`, `checks.copy_cost` | JonnesLin/weight-space-tax | MIT |
| `checks.beyond_reach` | Yangxinyee/steering-out-of-the-loop | MIT |
| `checks.check_record` | MIR-1 | Apache-2.0 |
| `quantize.kept` | a finding of Gemma-WSP-Research | MIT |
| `checks.route_ratio`, `directions.clip_outliers` | heretic-gguf: the idea only, our own code | AGPL-3.0 |

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

## Updates

- **27 Dec 2026:** License changed to MIT. Recipes with non-finite numbers, unmatched pairs or wrong item counts are refused, and `protect` works with constant activations.
- **24 Dec 2026:** First public version.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
