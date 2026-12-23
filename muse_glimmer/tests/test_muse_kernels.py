# SPDX-License-Identifier: Apache-2.0
"""CPU and optional live NPU checks. Run from repo root with python -m pytest."""

import os

import pytest

torch = pytest.importorskip("torch")
from muse_glimmer.csrc import ops  # noqa: E402

NPU = os.environ.get("MUSE_TEST_NPU") == "1"
card = pytest.mark.skipif(not NPU, reason="Set MUSE_TEST_NPU=1 on an isolated 310P3")


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    if NPU:
        import torch_npu  # noqa: F401

        torch.npu.config.allow_internal_format = True
        torch.npu.set_device(0)


def norm(x, eps):
    return x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()


def qkv_ref(x, cs):
    q, k, v = x.split([1024, 128, 128], -1)
    q = (
        norm(q.reshape(-1, 8, 128), 1e-5)
        .half()
        .mul(torch.tensor(3.87, dtype=torch.float16))
    )
    k = norm(k[:, None], 1e-5).half()

    def rotate(t):
        if cs is not None:
            # Match native NEOX: FP16 products before the final add/sub.
            c, s = cs[:, None].chunk(2, -1)
            a, b = t.chunk(2, -1)
            t = torch.cat((a * c - b * s, b * c + a * s), -1).half()
        return t.flatten(1)

    return rotate(q), rotate(k), v


def check(y, ref, tol):
    diff = (y.cpu().float() - ref.float()).abs()
    print(
        f"max_abs_diff={diff.max():.8g} mean_abs={diff.mean():.8g} equal={(diff == 0).float().mean():.6f}"
    )
    assert diff.max() <= tol


def test_qkv_ref():
    x = torch.randn(17, 1280).half()
    cs = torch.zeros(17, 128).half()
    cs[:, 64:] = 1
    q, k, v = qkv_ref(x, cs)
    for a, b in ((q, qkv_ref(x, None)[0]), (k, qkv_ref(x, None)[1])):
        first, second = b.reshape(len(x), -1, 128).chunk(2, -1)
        torch.testing.assert_close(a, torch.cat((-second, first), -1).flatten(1))
    assert torch.equal(v, x[:, -128:])


def cases(rows, lengths, window, page_size=64):
    pages = (max(lengths) + page_size - 1) // page_size
    cap = pages * len(lengths) + 1
    table = torch.randperm(cap - 1).reshape(-1, pages).int() + 1
    q = (torch.randn(len(lengths), rows, 8, 128) * 3.87).half()
    cache = torch.full((2, cap, page_size, 128), float("nan"), dtype=torch.float16)
    answers = []
    for i, length in enumerate(lengths):
        low = max(0, length - rows + 1 - window) if window else 0
        k, v = torch.randn(2, length - low, 128).half()
        ids = torch.arange(low, length)
        cache[:, table[i, ids // page_size].long(), ids % page_size] = torch.stack(
            (k, v)
        )
        table[i, : low // page_size] = -1  # unallocated / evicted SWA prefix
        pos = torch.arange(length - rows, length)[:, None]
        mask = ids > pos
        if window:
            mask |= ids <= pos - window
        scores = q[i].float() @ k.float().T / 128**0.5
        answers.append(
            scores.masked_fill(mask[:, None], -torch.inf).softmax(-1) @ v.float()
        )
    cache = cache.view(2, cap, page_size, 8, 16).transpose(2, 3).contiguous()
    return (
        q.flatten(0, 1).flatten(1),
        *cache,
        table,
        torch.tensor(lengths, dtype=torch.int32),
    ), torch.cat(answers).flatten(1)


def test_mask_oracle():
    (q, k, v, table, _), ref = cases(65, [2305], 2048)
    ids = torch.arange(257, 2305)
    keys, values = (
        t.transpose(1, 2).reshape(len(t), 64, 128)[table[0, ids // 64], ids % 64]
        for t in (k, v)
    )
    assert (table[0, :3] == -1).all()
    expected = (q[-1].view(8, 128).float() @ keys.float().T / 128**0.5).softmax(
        -1
    ) @ values.float()
    torch.testing.assert_close(ref[-1], expected.flatten())


@card
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize(
    "rows,lengths,window",
    [
        (1, [1], 2048),
        (1, [2048, 2049, 2050], 2048),
        (8, [129], 0),
        (16, [2049, 4097], 2048),
        (17, [2222], 2048),
        (64, [2048], 0),
        (65, [2305], 2048),
        (128, [4096], 2048),
        (137, [4000], 0),
        (16, [20481], 0),
        (8, [131071], 2048),
    ],
)
def test_attention(rows, lengths, window, page_size):
    args, ref = cases(rows, lengths, window, page_size)
    got = ops.attention(*(x.npu() for x in args), window)
    check(got, ref, 0.004)


@card
@pytest.mark.parametrize("rows", [3616, 4096])
def test_prefill_rms_add_output_and_next_quant(rows):
    import torch_npu

    x = torch.randn(rows, 6656).half().npu()
    w = torch.randn(6656).half().npu()
    residual = torch.randn_like(x)
    expected = residual + ops.rms(x, w, 1e-8, 1)
    dest = torch.empty_like(x)
    for span in (slice(0, rows // 2), slice(rows // 2, rows)):
        ops.rms(x[span], w, 1e-8, 1, residual[span], out=dest[span])
    assert torch.equal(dest.cpu().view(torch.int16), expected.cpu().view(torch.int16))
    ref_q, ref_scale = torch_npu.npu_dynamic_quant(expected)
    halves = [torch_npu.npu_dynamic_quant(t) for t in dest.chunk(2)]
    for ref, parts in zip((ref_q, ref_scale), zip(*halves)):
        assert torch.equal(ref.cpu().view(torch.uint8), torch.cat(parts).cpu().view(torch.uint8))


@card
def test_vector():
    x = torch.randn(33, 1280).half()
    x[0].zero_()
    x[1] *= 4096
    a = torch.randn(33, 64)
    for cs in (None, torch.cat([a.cos(), a.sin()], -1).half()):
        res = ops.qk(x.npu(), None if cs is None else cs.npu())
        for out, ref, tol in zip(res, qkv_ref(x, cs), [0.016, 0.004, 0]):
            check(out, ref, tol)
    x = torch.randn(17, 6656).half()
    x[0].zero_()
    w = torch.randn(6656).half()
    for eps, offset, weight in [
        (1e-5, 0, None),
        (1e-5, 1, w),
        (1e-8, 1, w),
        (1e-5, 0, w),
    ]:
        ref = norm(x, eps)
        if weight is not None:
            ref *= weight.float() + offset
        res = x if eps == 1e-8 else None
        if res is not None:
            ref = ref.half() + res
        out = ops.rms(
            x.npu(),
            None if weight is None else w.npu(),
            eps,
            offset,
            None if res is None else res.npu(),
        )
        check(out, ref.half(), 0.016)
    x, g = torch.randn(2, 17, 1024).half()
    check(ops.gate(x.npu(), g.npu()), x * g.float().sigmoid().half(), 0.002)
    v = torch.linspace(-2048, 2048, 202048)
    check(ops.softcap(v.npu()), torch.tanh(v * 0.19611613513818404 / 20) * 20, 2e-5)


@card
@pytest.mark.parametrize(
    "k,n", [(6656, 1280), (6656, 9984), (4992, 6656), (1024, 6656), (6656, 1024)]
)
def test_mm(k, n):
    import torch_npu

    w = torch.randint(-64, 64, (n, k), dtype=torch.int8)
    wz = torch_npu.npu_format_cast(w.npu(), 29).T
    ws = torch.rand(n) * 0.01
    for m in [8, 16, 32]:
        x = torch.randint(-64, 64, (m, k), dtype=torch.int8)
        xs = torch.rand(m) * 0.01
        xz = torch_npu.npu_format_cast(x.npu(), 29)
        ref = (x.float() @ w.float().T * ws * xs[:, None]).half()
        check(ops.mm(xz, wz, ws.npu(), xs.npu()), ref, 0)
        check(ops.mm(x.npu(), wz, ws.npu(), xs.npu()), ref, 0)


@card
@pytest.mark.parametrize("page_size", [64, 128])
def test_graph_attention_swa(page_size):
    # A single persistent page table with changed lengths and a poisoned tail.
    # 8 entries avoid sub-32B copy_ on 310P, only entry zero is active.
    args, ref = cases(16, [2056], 2048, page_size)
    q, k, v, table, _ = (x.npu() for x in args)
    length = torch.full((8,), 2056, dtype=torch.int32).npu()

    def fn():
        return ops.attention(q, k, v, table, length[:1], 2048)

    check(fn(), ref, 0.004)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = fn()
    for n in [2047, 2048, 2049, 2056, 0]:
        length.fill_(n)
        graph.replay()
        torch.npu.synchronize()
        if n:
            # Eager and captured must be bit-exact, not just close to FP32.
            assert torch.equal(out.cpu(), fn().cpu())
        else:
            assert not out.cpu().count_nonzero()


@card
def test_plugins():
    """Cover the two lazy hooks without importing the vLLM engine."""
    from types import SimpleNamespace
    from muse_glimmer.csrc import plugin, vector_plugin

    def fail(*args):
        raise AssertionError("unexpected fallback")

    attn = type("MuseGlimmerAttention", (), {"forward": fail})
    rms = type("MuseGlimmerRMSNorm", (), {"forward": fail})
    vector_plugin._patch(
        SimpleNamespace(MuseGlimmerAttention=attn, MuseGlimmerRMSNorm=rms)
    )
    layer = attn()
    layer.num_heads, layer.num_kv_heads, layer.head_dim = 8, 1, 128
    layer.use_qk_norm, layer.use_output_gate, layer.scale_query_by = True, True, 3.87
    layer.qk_norm = SimpleNamespace(eps=1e-5)
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.randn(32, 128).half().npu())
    x = torch.randn(8, 6656).half().npu()
    packed, g = torch.randn(8, 1280).half().npu(), torch.randn(8, 1024).half().npu()
    layer.qkv_proj = lambda _: (packed, None)
    layer.attn = lambda q, k, v: q
    layer.output_gate_proj = lambda _: (g, None)
    layer.o_proj = lambda y: (y, None)
    out = layer.forward(torch.arange(8).npu(), x)
    q = qkv_ref(packed.cpu(), layer.rotary_emb.cos_sin_cache[:8].cpu())[0]
    check(out, q * g.cpu().float().sigmoid().half(), 0.016)
    r = rms()
    r.weight, r.eps, r.weight_offset = None, 1e-5, 0
    check(r.forward(x), norm(x.cpu(), 1e-5), 0.004)

    args, ref = cases(8, [2051], 2048, 128)
    q, k, v, table, length = (t.npu() for t in args)
    impl = type("AscendAttentionBackendImpl310", (), {"forward_impl": fail})()
    impl.num_heads, impl.num_kv_heads, impl.head_size = 8, 1, 128
    impl.sliding_window, impl.scale = 2048, 128**-0.5
    impl.key_cache, impl.value_cache = k, v
    module = SimpleNamespace(install_window=lambda _: None)
    plugin._patch_swa(module)
    module.install_window(impl)
    md = SimpleNamespace(
        seq_lens=length,
        block_tables=table[None] if table.ndim == 1 else table,
        num_actual_tokens=8,
        actual_seq_lengths_q=[8],
    )
    out = impl.forward_impl(q, None, None, None, md, torch.empty_like(q))
    check(out, ref, 0.004)


@card
def test_mm_plugin():
    from types import SimpleNamespace
    import torch_npu
    from muse_glimmer.csrc import mm_plugin

    class Scheme:
        def apply(self, layer, x, bias, rank):
            return "fallback"

    mm_plugin._patch(SimpleNamespace(AscendW8A8DynamicLinearMethod310=Scheme))
    x = torch.randn(16, 6656).half().npu()
    w = torch.randint(-127, 128, (1280, 6656), dtype=torch.int8).npu()
    layer = SimpleNamespace(
        prefix="model.layers.12.self_attn.qkv_proj",
        weight=torch_npu.npu_format_cast(w, 29).T,
        weight_scale=(torch.rand(1280) * 0.001).npu(),
    )
    quantized, xs = torch_npu.npu_dynamic_quant(x)
    ref = torch_npu.npu_quant_matmul(
        quantized,
        layer.weight,
        layer.weight_scale,
        pertoken_scale=xs,
        output_dtype=x.dtype,
    )
    check(Scheme().apply(layer, x), ref.cpu(), 0.001)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = Scheme().apply(layer, x)
    graph.replay()
    torch.npu.synchronize()
    check(result, ref.cpu(), 0.001)
    layer.prefix = "draft_model.layers.12.self_attn.qkv_proj"
    assert Scheme().apply(layer, x) == "fallback"


def test_gate_and_softcap_identity():
    z = torch.linspace(-1e4, 1e4, 202048)
    ref = 20 * torch.tanh(z * 0.19611613513818404 / 20)
    logistic = 40 * torch.sigmoid(z * 0.019611613513818404) - 20
    torch.testing.assert_close(logistic, ref, rtol=0, atol=1e-5)
    assert ref.abs().max() <= 20 and torch.all(ref.diff() >= 0)


def test_projection_layouts():
    # The last wave of four cores is needed for both gate_up and QKV.
    for k, n in [(6656, 9984), (4992, 6656), (6656, 1280), (1024, 6656)]:
        for m in (8, 16, 32):
            nt = 32 if m == 32 and k == 6656 else 64
            assert (max(16, m) + 2 * nt) * k <= 1024**2
            columns = []
            for core in range(8):
                step, start = nt * 8, nt * core
                tiles = (n - start + step - 1) // step
                for i in range(tiles):
                    columns.extend(range(start + i * step, start + i * step + nt))
            assert sorted(columns) == list(range(n))


@card
@pytest.mark.parametrize("page_size", [64, 128])
def test_backend_nz_cache_writes(page_size):
    """Stock cache writer -> 4096-row chunk crossing the exact W boundary."""
    import torch_npu

    rows = 4096
    shape = (rows // page_size, 8, page_size, 16)
    cache = tuple(
        torch_npu.empty_with_format(
            shape, device="npu", dtype=torch.float16, acl_format=29
        )
        for _ in range(2)
    )
    assert all(torch_npu.get_npu_format(t) == 29 for t in cache)
    table = torch.randperm(shape[0], dtype=torch.int32)
    slots = (
        table[:, None] * page_size + torch.arange(page_size, dtype=torch.int32)
    ).flatten()
    q = torch.zeros(rows, 1024, dtype=torch.float16).npu()
    k = torch.zeros(rows, 1, 128, dtype=torch.float16)
    v = torch.zeros_like(k)
    v[0, 0, 0] = 1024
    v[2048, 0, 1] = -1024
    torch_npu._npu_reshape_and_cache(
        key=k.npu(),
        value=v.npu(),
        key_cache=cache[0],
        value_cache=cache[1],
        slot_indices=slots.npu(),
    )
    got = ops.attention(
        q, *cache, table.npu(), torch.tensor([rows], dtype=torch.int32).npu(), 2048
    )
    y = got.cpu().view(rows, 8, 128)
    assert (y[2047, :, 0] == 0.5).all() and (y[2047, :, 1] == 0).all()
    assert (y[2048, :, 0] == 0).all() and (y[2048, :, 1] == -0.5).all()
    assert (y[4095, :, 1] == -0.5).all() and not y[:, :, 2:].count_nonzero()


def test_fake_ops_fullgraph():
    from muse_glimmer.csrc import dispatcher  # noqa: F401

    def forward(x, w):
        y = torch.ops.muse_310p.rms(x, None, 1e-5, 0.0)
        packed = torch.ops.muse_310p.projection(
            y, w, w.new_empty((1280,), dtype=torch.float32)
        )
        q, k, v = torch.ops.muse_310p.qk(packed, None, 3.87, 1e-5)
        return torch.ops.muse_310p.gate(q, q), k, v

    compiled = torch.compile(forward, fullgraph=True, dynamic=True, backend="eager")
    for m in [1, 16, 4096]:
        x = torch.empty(m, 6656, dtype=torch.float16, device="meta")
        w = torch.empty(6656, 1280, dtype=torch.int8, device="meta")
        q, k, v = compiled(x, w)
        assert q.shape == (m, 1024) and k.shape == v.shape == (m, 128)


def test_swa_dispatch_respects_window_and_capture(monkeypatch):
    """A graph must never bake the eager one-window shortcut into replay."""
    from types import SimpleNamespace as NS
    from muse_glimmer.csrc import plugin

    impl = type("AscendAttentionBackendImpl310", (), {})()
    impl.num_heads, impl.num_kv_heads, impl.head_size = 8, 1, 128
    impl.sliding_window, impl.scale = 2048, 128**-0.5
    impl.key_cache = impl.value_cache = NS(shape=(32, 8, 128, 16))
    fallback = object()
    impl.forward_impl = lambda *args: fallback
    module = NS(install_window=lambda _: None)
    plugin._patch_swa(module)
    module.install_window(impl)
    capture = False
    monkeypatch.setattr(
        torch, "npu", NS(is_current_stream_capturing=lambda: capture), raising=False
    )
    q = NS(dtype=torch.float16, device=NS(type="npu"), numel=lambda: 1024)
    q.view = lambda *args: torch.zeros(1, 1024)
    output = torch.zeros(1, 1024)
    table = torch.zeros(1, 32, dtype=torch.int32)

    class Length:
        ndim = 1
        device = q.device

        def __len__(self):
            return 1

    md = NS(
        seq_lens=Length(),
        block_tables=table,
        num_actual_tokens=1,
        actual_seq_lengths_q=[1],
        seq_lens_list=[2048],
        attn_state=NS(name="ChunkedPrefill"),
    )
    monkeypatch.setattr(ops, "attention", lambda *args: torch.ones_like(output))
    assert impl.forward_impl(q, None, None, None, md, output) is fallback
    md.seq_lens_list = [2049]
    # The next native full-attention layer still needs its CPU hostData.
    host_len = md.seq_lens
    host_len.device = torch.device("cpu")
    host_len.to = lambda **kwargs: Length()
    assert impl.forward_impl(q, None, None, None, md, output) is output
    assert output.eq(1).all()
    assert md.seq_lens is host_len
    md.seq_lens = Length()
    md.seq_lens_list = [1]
    md.attn_state.name = "DecodeOnly"
    capture = True
    output.zero_()
    assert impl.forward_impl(q, None, None, None, md, output) is output
    assert output.eq(1).all()


@pytest.mark.parametrize('rows', [4128, 6912, 8192])
def test_wide_swa_uses_absolute_causal_ends(monkeypatch, rows):
    from types import SimpleNamespace as NS
    from muse_glimmer.csrc import plugin

    monkeypatch.setenv('MUSE_PREFILL_MODE', 'stagger')
    monkeypatch.setattr(torch, 'npu', NS(is_current_stream_capturing=lambda: False), raising=False)
    impl = type('AscendAttentionBackendImpl310', (), {})()
    impl.num_heads, impl.num_kv_heads, impl.head_size = 8, 1, 128
    impl.sliding_window, impl.scale = 2048, 128**-0.5
    impl.key_cache = impl.value_cache = NS(shape=(256, 8, 128, 16))
    impl.forward_impl = lambda *args: None
    module = NS(install_window=lambda _: None)
    plugin._patch_swa(module)
    module.install_window(impl)
    q = NS(dtype=torch.float16, device=NS(type='npu'))
    data = torch.arange(rows, dtype=torch.int32)[:, None].expand(-1, 1024).contiguous()
    q.view = lambda *args: data
    q.numel = data.numel
    dst = torch.empty_like(data)
    ends = []

    def attention(x, k, v, table, length, window):
        assert len(x) <= 4096 and window == 2048
        assert int(length[0]) == 20000 - rows + int(x[-1, 0]) + 1
        ends.append(int(length[0]))
        return x

    monkeypatch.setattr(ops, 'attention', attention)
    lengths = torch.tensor([20000], dtype=torch.int32)
    class HostLengths:
        ndim = 1
        device = 'cpu'

        def __len__(self):
            return 1

        def to(self, **kwargs):
            return lengths

    md = NS(seq_lens=HostLengths(),
            block_tables=torch.zeros((1, 256)), num_actual_tokens=rows,
            actual_seq_lengths_q=[rows], seq_lens_list=[20000], attn_state=NS(name='ChunkedPrefill'))
    assert impl.forward_impl(q, None, None, None, md, dst) is dst
    assert len(ends) == 2 and ends[-1] == 20000
    assert torch.equal(dst, data) and lengths.item() == 20000


def test_qk_scalar_rounds_to_activation_dtype(monkeypatch):
    """NPU aten.mul rounds the Python scalar to FP16 before multiplying."""
    monkeypatch.setattr(ops, "_nd", lambda *args: None)
    received = []
    monkeypatch.setattr(
        ops, "_launch", lambda name, tensors, n, scale, eps: received.append(scale)
    )
    ops.qk(torch.empty((1, 1280), dtype=torch.float16), scale=3.87)
    assert received == [3.869140625]


@pytest.mark.parametrize("prefill_norm", [False, True])
def test_decode_only_vectors(monkeypatch, prefill_norm):
    from types import SimpleNamespace as NS
    from muse_glimmer.csrc import vector_plugin

    class Norm:
        weight = None
        eps = 1e-5
        weight_offset = 0

        def forward(self, x):
            return "native"

    class Attn:
        def forward(self, positions, states):
            return "native"

    capture = False
    monkeypatch.setattr(
        torch, "npu", NS(is_current_stream_capturing=lambda: capture), raising=False
    )
    x = NS(device=NS(type="npu"), dtype=torch.float16)
    vector_plugin._patch(
        NS(MuseGlimmerAttention=Attn, MuseGlimmerRMSNorm=Norm),
        decode_only=True,
        prefill_norm=prefill_norm,
    )
    assert Attn().forward(None, x) == "native"
    capture = True
    monkeypatch.setattr(torch.ops.muse_310p, "rms", lambda x, w, eps, offset: "fused")

    class Hidden:
        device = NS(type="npu")
        dtype = torch.float16
        ndim = 2

        def size(self, axis):
            return (16, 6656)[axis]

        def __len__(self):
            return 16

        def is_contiguous(self):
            return True

    assert Norm().forward(Hidden()) == "fused"
    capture = False
    assert Norm().forward(Hidden()) == ("fused" if prefill_norm else "native")
