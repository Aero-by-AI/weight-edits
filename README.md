# weight-edits

Edit the weights of a language model with small, portable, reversible changes. A numpy library: no PyTorch, no engine, no model required.

Every method returns a low-rank change, `dW = U V^T`, for one tensor. Changes are grouped in a **recipe**, a small `.npz` file that carries the fingerprint of the original weight and refuses to be applied to anything else. Whoever writes to the engine only has to add a matrix.

## Example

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

Install: copy the `weight_edits` folder next to your code and `pip install numpy`. Python 3.10 or newer; tested on Linux and Windows 11 with Python 3.14.

## What is inside

| Module | What it does |
| --- | --- |
| `directions` | find the direction of a behavior from activations; measure how well it separates and whether it is just noise |
| `edits` | remove a direction, pick the neurons that write it, store one or many memories (ROME, MEMIT), change only a few neurons |
| `conditional` | edits that act only on a topic, written inside the weight: a proportional switch and a gate built from a little-used neuron |
| `quantize` | how much of an edit survives going back to Q8_0, BF16 or, through `ggml`, other GGML formats |
| `loops` | find where generated text starts repeating itself |
| `checks` | what to look at after an edit: cost on copied text, new against unlocked ability, routing, completeness of the record |
| `recipe` | the file format, dose, and the random control of the same size |
| `engine` | what each method needs from an engine, and safe apply and undo |

Methods work on dense matrices; most also take one expert of a mixture-of-experts tensor (`expert=`).

## Plug in your engine

Write a class with `weight(tensor, expert=None)` and `put(tensor, matrix, expert=None)`. `engine.MemoryEngine` is the template. `engine.missing_for({"read", "write", ...})` lists, for each method, what your engine still lacks.

## What it does not do

- It does not collect activations: they come from your engine, one token per row.
- It does not promise that an edit helps. Always compare with `recipe.random_control()` and with prompts that were not used to build the edit.
- A small edit can disappear in quantization. Check with `quantize.kept` before you trust it.

## Test

```
python test_weight_edits.py
```

23 tests on synthetic data; one compares with scipy and is skipped if scipy is missing. `check_on_gguf.py` reads real tensors from a GGUF file and shows how much of an edit survives in each format; it needs the `gguf` package and a compiled `libggml-base`.

## Credits

Everything was rewritten in numpy; no third-party file was copied. We did not reproduce the numbers reported by the authors.

| Here | Idea from | License |
| --- | --- | --- |
| `directions.pairs`, `edits.few_neurons`, `loops` | Eppy-EpHard/AHA and weight-space-lp | MIT |
| `directions.protect`, `directions.remove_mean`, `conditional.switch` | rumination-gate | MIT |
| `conditional.gate`, `probe`, `threshold`, `constant`, `least_used` | kevinpl07/weight-patching | MIT |
| `edits.memories`, `edits.joint_memories` | ROME and MEMIT, seen in krexito/weight-space-index | Apache-2.0 |
| `edits.remove_direction`, `edits.neurons`, per-expert editing | an MIT edit seen in knowing-is-not-committing | Apache-2.0 |
| `checks.copy_classes`, `checks.copy_cost` | JonnesLin/weight-space-tax | MIT |
| `checks.check_record` | MIR-1 | Apache-2.0 |
| `quantize.kept` | a finding of Gemma-WSP-Research | MIT |
| `checks.route_ratio`, `directions.clip_outliers` | heretic-gguf: the idea only, our own code | AGPL-3.0 |

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)
