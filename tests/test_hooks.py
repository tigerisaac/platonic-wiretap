"""Hook and extraction checks on a tiny randomly initialised Llama (no weight download)."""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from platonic.extract import collect_states, subject_token_index  # noqa: E402
from platonic.intervene import generate, patch_residual  # noqa: E402
from platonic.models import get_blocks, n_residual  # noqa: E402

TOKENIZER = "Qwen/Qwen3.5-0.8B"  # already in the local HF cache; any fast tokenizer works


@pytest.fixture(scope="module")
def tiny():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer not cached: {e}")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
                                   pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).eval()
    return model, tok


def test_blocks(tiny):
    model, _ = tiny
    assert len(get_blocks(model)) == 4 and n_residual(model) == 5


def test_subject_index(tiny):
    _, tok = tiny
    p = "The capital of the Czech Republic is"
    i = subject_token_index(tok, p, "the Czech Republic")
    ids = tok(p, add_special_tokens=True)["input_ids"]
    assert "Republic" in tok.decode(ids[i]) and "is" in tok.decode(ids[i + 1 :])


def test_left_padding_matches_unpadded(tiny):
    model, tok = tiny
    prompts = ["The capital of France is", "The book The Lord of the Rings was written by"]
    subs = ["France", "The Lord of the Rings"]
    pos = [subject_token_index(tok, p, s) for p, s in zip(prompts, subs)]
    batched = collect_states(model, tok, prompts, pos, batch_size=2).float()
    for j, (p, q) in enumerate(zip(prompts, pos)):
        single = collect_states(model, tok, [p], [q], batch_size=1).float()[:, 0]
        assert torch.allclose(batched[:, j], single, atol=2e-2), j


def test_fast_extraction_matches_hf_hidden_states(tiny):
    """Hook capture + early stop + length sorting must equal HF output_hidden_states (unpadded)."""
    model, tok = tiny
    prompts = ["The capital of France is Paris.\nThe capital of Germany is Berlin.\nThe capital of Mali is",
               "Iron is", "The book The Lord of the Rings was written by", "Jaws is a film directed by"]
    subs = ["Mali", "Iron", "The Lord of the Rings", "Jaws"]
    pos = [subject_token_index(tok, p, s) for p, s in zip(prompts, subs)]
    layers = [0, 1, 3]
    fast = collect_states(model, tok, prompts, pos, layers=layers, batch_size=3).float()
    for j, (p, q) in enumerate(zip(prompts, pos)):
        ids = tok([p], return_tensors="pt")["input_ids"]
        hs = model(ids, output_hidden_states=True).hidden_states
        ref = torch.stack([hs[r][0, q] for r in layers])
        assert torch.allclose(fast[:, j], ref, atol=2e-2), j


def test_sorted_generation_preserves_order(tiny):
    model, tok = tiny
    prompts = ["The capital of France is Paris.\nThe capital of Germany is Berlin.\nThe capital of Mali is",
               "Iron is", "The film Jaws was directed by", "A"]
    batched = generate(model, tok, prompts, max_new_tokens=4, batch_size=2)
    single = [generate(model, tok, [p], max_new_tokens=4)[0] for p in prompts]
    assert batched == single


def test_patch_replaces_state_and_propagates(tiny):
    model, tok = tiny
    prompt = "The capital of France is"
    q = subject_token_index(tok, prompt, "France")
    ids = tok([prompt], return_tensors="pt")["input_ids"]
    vec = torch.randn(1, 32) * 3
    # Note: transformers>=5 records output_hidden_states[r] *before* user hooks on block r-1 run,
    # so we verify the patch through the input that block r actually receives.
    seen = {}
    n_hooks = len(get_blocks(model)[2]._forward_pre_hooks)

    def observe(_m, a):
        seen["x"] = a[0].clone()

    pre = get_blocks(model)[2].register_forward_pre_hook(observe)
    base = model(ids, output_hidden_states=True).hidden_states
    base_in = seen["x"]
    pre.remove()
    with patch_residual(model, 2, torch.tensor([q]), vec):
        pre = get_blocks(model)[2].register_forward_pre_hook(observe)  # runs after the patch hook
        hs = model(ids, output_hidden_states=True).hidden_states
        pre.remove()
    assert torch.allclose(base_in, base[2])  # residual index r == input to block r
    assert torch.allclose(seen["x"][0, q], vec[0], atol=1e-5)
    assert torch.allclose(seen["x"][0, :q], base[2][0, :q])  # earlier tokens untouched
    assert not torch.allclose(hs[3][0, -1], base[3][0, -1])  # later tokens see it via attention
    assert len(get_blocks(model)[2]._forward_pre_hooks) == n_hooks  # our hook removed


def test_patched_generate_runs(tiny):
    model, tok = tiny
    prompts = ["The capital of France is", "The capital of the United Kingdom is"]
    pos = [subject_token_index(tok, p, s) for p, s in zip(prompts, ["France", "the United Kingdom"])]
    plain = generate(model, tok, prompts, max_new_tokens=3)
    same = generate(model, tok, prompts, max_new_tokens=3, patch_layer=2, patch_positions=pos,
                    patch_vectors=collect_states(model, tok, prompts, pos, layers=[2])[0].float())
    assert plain == same  # patching a prompt with its own key is a no-op
    swapped = generate(model, tok, prompts, max_new_tokens=3, patch_layer=0, patch_positions=pos,
                       patch_vectors=torch.randn(2, 32) * 50)
    assert len(swapped) == 2


class _Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)

    def forward(self, hidden_states, trace=None, t=None, l=None, **_):
        if trace is not None:  # record the input as the block actually receives it (post pre-hooks)
            trace.append((t, l, hidden_states.detach().clone()))
        return hidden_states + torch.tanh(self.lin(hidden_states))


class _TinyLooped(torch.nn.Module):
    """Ouro-shaped toy: one block stack run `total_ut_steps` times, normalised between loops."""

    def __init__(self, vocab, d=16, n_layers=3, loops=3):
        super().__init__()
        from types import SimpleNamespace

        self.config = SimpleNamespace(total_ut_steps=loops)
        self.model = torch.nn.Module()
        self.model.embed = torch.nn.Embedding(vocab, d)
        self.model.layers = torch.nn.ModuleList(_Block(d) for _ in range(n_layers))
        self.norm = torch.nn.LayerNorm(d)
        self.trace: list[tuple[int, int, torch.Tensor]] = []

    def forward(self, input_ids, **_):
        h = self.model.embed(input_ids)
        for t in range(self.config.total_ut_steps):
            for l, b in enumerate(self.model.layers):
                h = b(h, trace=self.trace, t=t, l=l)
            h = self.norm(h)
        return h


def test_loop_aware_capture_and_patch(tiny):
    from platonic.hooks import VirtualHooks
    from platonic.models import default_layers, n_virtual

    _, tok = tiny
    torch.manual_seed(0)
    m = _TinyLooped(len(tok)).eval()
    L, T = 3, 3
    assert n_virtual(m) == 9 and default_layers(m, 0.3, 0.7) == [1, 2, 4, 5, 7, 8]
    prompts, pos = ["The capital of France is", "Iron is"], [3, 0]
    m.trace.clear()
    for p in prompts:  # reference trace, one prompt at a time
        m(tok([p], return_tensors="pt")["input_ids"])
    ref = {}
    for k, (t, l, h) in enumerate(m.trace):
        ref[(k // (L * T), t * L + l)] = h[0]
    got = collect_states(m, tok, prompts, pos, layers=[0, 2, 4, 8], batch_size=2).float()
    for li, v in enumerate([0, 2, 4, 8]):
        for j in range(2):
            assert torch.allclose(got[li, j], ref[(j, v)][pos[j]], atol=2e-3), (v, j)

    # patch loop 2, layer 1 (v = 4): earlier loops unchanged, the patched input is the vector
    ids = tok([prompts[0]], return_tensors="pt")["input_ids"]
    vec = torch.randn(1, 16)
    m.trace.clear()
    with patch_residual(m, 4, torch.tensor([3]), vec):
        m(ids)
    patched = {t * L + l: h[0] for t, l, h in m.trace}
    assert torch.allclose(patched[4][3], vec[0])
    assert torch.allclose(patched[3], ref[(0, 3)])
    assert not torch.allclose(patched[8][3], ref[(0, 8)][3])
    assert not m.model.layers[1]._forward_pre_hooks and not m._forward_pre_hooks


def test_logprob_selection_matches_full_vocab(tiny):
    from platonic.intervene import next_token_logprobs

    model, tok = tiny
    prompts = ["The capital of France is", "Iron is", "The film Jaws was directed by"]
    full = next_token_logprobs(model, tok, prompts, batch_size=2)
    ids = [5, 17, 1000, 42]
    assert torch.allclose(next_token_logprobs(model, tok, prompts, batch_size=2, token_ids=ids), full[:, ids])
    assert torch.equal(next_token_logprobs(model, tok, prompts, batch_size=2, top1=True), full.argmax(1))


def test_fixed_prompt_readout_matches_full(tiny):
    from platonic.intervene import fixed_prompt_readout, next_token_logprobs

    model, tok = tiny
    prompt = "Shakespeare -> Shakespeare\nthe Moon -> the Moon\nx ->"
    q = subject_token_index(tok, prompt, "x")
    n_tok = len(tok(prompt)["input_ids"])
    vec = torch.randn(5, 32) * 3
    ids = [3, 99, 1234]
    for pos in (q, n_tok - 1):  # identity readout (2 trailing tokens) and lens readout (last token)
        full = next_token_logprobs(model, tok, [prompt] * 5, batch_size=2, patch_layer=2,
                                   patch_positions=[pos] * 5, patch_vectors=vec, token_ids=ids)
        fast = fixed_prompt_readout(model, tok, prompt, pos, vec, 2, token_ids=ids, batch_size=2)
        assert torch.allclose(full, fast, atol=1e-4), pos


def test_sequence_states_match_single_position(tiny):
    from platonic.extract import collect_sequence_states

    model, tok = tiny
    p = "The capital of France is Paris, and the capital of Mali is"
    ids = tok(p)["input_ids"]
    seq = collect_sequence_states(model, [ids], layers=[1, 3], start=2)[0].float()
    for q in (2, 5, len(ids) - 1):
        one = collect_states(model, tok, [p], [q], layers=[1, 3]).float()[:, 0]
        assert torch.allclose(seq[:, q - 2], one, atol=2e-2), q


def test_fast_greedy_matches_generate(tiny):
    from platonic.intervene import fast_greedy

    model, tok = tiny
    prompts = ["The capital of France is", "Iron is", "The film Jaws was directed by"]
    ref = generate(model, tok, prompts, max_new_tokens=6, batch_size=1)
    got = fast_greedy(model, tok, prompts, max_new_tokens=6, batch_size=3, stop_ids=[-1])
    assert [tok.decode(g) for g in got] == ref
