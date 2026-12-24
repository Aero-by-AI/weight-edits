"""What an engine has to offer. Each method says what it needs; the adapter says what it has.

read         weight(tensor, expert=None) -> matrix [output, input]
write        put(tensor, matrix, expert=None)
input        activation that ENTERS a tensor, per token (the x in y = W x)
state        state at the output of a layer, per token
final_state  state that enters the last matrix (output.weight)
routes       usage counts [layer, expert]
tokens       ids of the generated tokens
nll          loss per token on a given text
"""
NEEDS = {
    'edits.remove_direction': {'read', 'write', 'state'},
    'edits.neurons': {'read', 'input', 'state'},
    'edits.memories (output.weight)': {'read', 'write', 'final_state'},
    'edits.memories (middle layer)': {'read', 'write', 'input'},
    'edits.few_neurons': {'read', 'write', 'input', 'state', 'tokens'},
    'conditional.switch': {'read', 'write', 'input', 'state'},
    'conditional.gate': {'read', 'write', 'input'},
    'loops': {'tokens'},
    'quantize.kept': {'read'},
    'checks.copy_cost': {'tokens', 'nll'},
    'checks.route_ratio': {'routes'},
}


def missing_for(has):
    """{method: what is missing}. Empty = it can be used on this engine."""
    has = set(has)
    return {m: sorted(e - has) for m, e in NEEDS.items()}


def apply(engine, recipe, verify=True):
    """Write the recipe; if anything fails midway, restore the originals. Returns the function that undoes it."""
    targets = [(t, None if e < 0 else e) for t, e in recipe.targets()]
    before = {a: engine.weight(*a).copy() for a in targets}
    new = {a: recipe.apply(a[0], before[a], a[1], verify) for a in targets}   # checks everything before writing
    done = []

    def undo():
        for a in done:
            engine.put(a[0], before[a], a[1])
    try:
        for a in targets:
            done.append(a)
            engine.put(a[0], new[a], a[1])
    except BaseException:
        undo()
        raise
    return undo


class MemoryEngine:
    """Reference engine: a dict of matrices. A template for adapters, and useful for tests."""
    has = {'read', 'write'}

    def __init__(self, weights):
        self.p = weights

    def weight(self, tensor, expert=None):
        return self.p[tensor] if expert is None else self.p[tensor][expert]

    def put(self, tensor, W, expert=None):
        if expert is None:
            self.p[tensor] = W
        else:
            self.p[tensor][expert] = W
