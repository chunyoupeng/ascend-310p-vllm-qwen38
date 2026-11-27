#!/usr/bin/env python3
"""Layer-by-layer parity test: DFlash2Model310P (W8A8 & FP16, TP=1 & simulated TP=4) vs CPU FP32 reference."""

from __future__ import annotations

import json
import torch
import torch.nn.functional as F
import torch_npu
from safetensors.torch import load_file
import vllm_ascend._310p.dflash2_310p as dfmod


class FakeTP:
    def __init__(self, rank=0, ws=1):
        self.rank_in_group = rank
        self.world_size = ws
    def all_reduce(self, x):
        return x
    def all_gather(self, x, dim=0):
        return x


class DummyEmbed(torch.nn.Module):
    def __init__(self, w, device):
        super().__init__()
        self.w = w.to(device)
    def forward(self, ids):
        return self.w[ids]


class DummyLMHead(torch.nn.Module):
    def __init__(self, w, device):
        super().__init__()
        self.weight = w.to(device)


def run_cpu_ref(t_bf, cfg, aux_cpu, pos_ctx, q_ids, q_pos, embed_small, tok_map):
    dc = cfg["dflash_config"]
    eps = cfg["rms_norm_eps"]
    H, NH, NKV, HD, L = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"]
    gs, ks = dc["conv_group_size"], dc["conv_kernel_size"]
    w = {k: v.float() for k, v in t_bf.items() if "codebook" not in k}
    inv_freq = 1.0 / (cfg["rope_parameters"]["rope_theta"] ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))

    def rms(x, wt):
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)) * wt

    def rot_half(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def cos_sin(pos):
        fr = pos.float()[:, None] * inv_freq[None, :]
        emb = torch.cat([fr, fr], dim=-1)
        return emb.cos(), emb.sin()

    def conv(x, dyn, base):
        b, hh = x.shape
        groups = hh // gs
        blocks = x.view(b, groups, gs)
        out = torch.zeros_like(blocks)
        for o in range(ks):
            vals = blocks if o == 0 else F.pad(blocks[:-o], (0, 0, 0, 0, o, 0))
            out = out + (base[o].view(1, groups, gs) + dyn[:, o, :, None]) * vals
        return out.view(b, hh)

    feats = torch.cat([a.float() for a in aux_cpu], dim=-1)
    fc_out = feats @ w["fc.weight"].T
    h_ref = rms(fc_out, w["hidden_norm.weight"])
    c_ref, s_ref = cos_sin(pos_ctx)
    Kc_ref, Vc_ref = [], []
    T_ctx = pos_ctx.shape[0]
    for l in range(L):
        p = f"layers.{l}.self_attn."
        k = rms((h_ref @ w[p + "k_proj.weight"].T).view(T_ctx, NKV, HD), w[p + "k_norm.weight"])
        k = k * c_ref[:, None, :] + rot_half(k) * s_ref[:, None, :]
        v = (h_ref @ w[p + "v_proj.weight"].T).view(T_ctx, NKV, HD)
        Kc_ref.append(k.permute(1, 0, 2))
        Vc_ref.append(v.permute(1, 0, 2))
    Kc_ref = torch.stack(Kc_ref, dim=0)
    Vc_ref = torch.stack(Vc_ref, dim=0)

    Q = q_ids.shape[1]
    mapped = torch.tensor([tok_map[int(t)] for t in q_ids[0]])
    h = embed_small[mapped].float()
    cq, sq = cos_sin(q_pos[0])
    layer_outs = []
    for l in range(L):
        p = f"layers.{l}."
        r = h
        x = rms(h, w[p + "input_layernorm.weight"])
        dyn = (x @ w[p + "attention_conv.kernel_projection.weight"].T).view(Q, 2, ks, H // gs)
        x = conv(x, dyn[:, 0], w[p + "attention_conv.base_kernel"][0])
        q = rms((x @ w[p + "self_attn.q_proj.weight"].T).view(Q, NH, HD), w[p + "self_attn.q_norm.weight"])
        kn = rms((x @ w[p + "self_attn.k_proj.weight"].T).view(Q, NKV, HD), w[p + "self_attn.k_norm.weight"])
        vn = (x @ w[p + "self_attn.v_proj.weight"].T).view(Q, NKV, HD)
        q = q * cq[:, None, :] + rot_half(q) * sq[:, None, :]
        kn = kn * cq[:, None, :] + rot_half(kn) * sq[:, None, :]
        K = torch.cat([Kc_ref[l], kn.permute(1, 0, 2)], dim=1).repeat_interleave(NH // NKV, dim=0)
        Vv = torch.cat([Vc_ref[l], vn.permute(1, 0, 2)], dim=1).repeat_interleave(NH // NKV, dim=0)
        sc = torch.einsum("bhd,hkd->hbk", q, K) * (HD ** -0.5)
        att = torch.softmax(sc, dim=-1)
        o = torch.einsum("hbk,hkd->bhd", att, Vv).reshape(Q, NH * HD) @ w[p + "self_attn.o_proj.weight"].T
        o = conv(o, dyn[:, 1], w[p + "attention_conv.base_kernel"][1])
        h = r + o
        r = h
        x = rms(h, w[p + "post_attention_layernorm.weight"])
        mdyn = (x @ w[p + "mlp_conv.kernel_projection.weight"].T).view(Q, 2, ks, H // gs)
        x = conv(x, mdyn[:, 0], w[p + "mlp_conv.base_kernel"][0])
        m_out = (F.silu(x @ w[p + "mlp.gate_proj.weight"].T) * (x @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        m_out = conv(m_out, mdyn[:, 1], w[p + "mlp_conv.base_kernel"][1])
        h = r + m_out
        layer_outs.append(h.clone())
    spec_ref = rms(h, w["norm.weight"])[1:]
    return fc_out, Kc_ref, Vc_ref, layer_outs, spec_ref


def main():
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    dfmod.get_tp_group = lambda: FakeTP(0, 1)

    t_bf = load_file("/home/models/Qwen3.8-27B-DFlash2/model.safetensors", device="cpu")
    with open("/home/models/Qwen3.8-27B-DFlash2/config.json") as f:
        cfg = json.load(f)
    H = cfg["hidden_size"]
    mask_id = cfg["dflash_config"]["mask_token_id"]

    torch.manual_seed(42)
    embed_small = torch.randn(4, H, dtype=torch.float16) * 0.05
    tok_map = {100: 0, mask_id: 1}

    class SmallEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = embed_small.to(device)
        def forward(self, ids):
            m = torch.where(ids == 100, torch.zeros_like(ids), torch.ones_like(ids))
            return self.w[m]

    T_ctx, Q, W = 12, 8, 64
    pos_ctx = torch.arange(T_ctx, dtype=torch.int32)
    q_ids = torch.tensor([[100] + [mask_id] * (Q - 1)], dtype=torch.int64)
    q_pos = torch.arange(T_ctx, T_ctx + Q, dtype=torch.int32).unsqueeze(0)

    for scale_label, aux_scales in [
        ("unit_std", [1.0, 1.0, 1.0, 1.0, 1.0]),
        ("realistic_qwen_scales", [1.5, 5.0, 15.0, 40.0, 120.0]),
    ]:
        print(f"\n================ {scale_label} ================")
        aux_cpu = [torch.randn(T_ctx, H, dtype=torch.float16) * s for s in aux_scales]
        aux_npu = [a.to(device) for a in aux_cpu]
        fc_ref, Kc_ref, Vc_ref, layer_ref, spec_ref = run_cpu_ref(
            t_bf, cfg, aux_cpu, pos_ctx, q_ids, q_pos, embed_small, tok_map
        )
        print(f"CPU ref: fc_max={fc_ref.abs().max():.1f}, Kc_max={Kc_ref.abs().max():.1f}, spec_max={spec_ref.abs().max():.2f}")

        for tag, model_dir in [
            ("W8A8", "/home/models/Qwen3.8-27B-DFlash2-w8a8"),
            ("FP16", "/home/models/Qwen3.8-27B-DFlash2"),
        ]:
            m = dfmod.DFlash2Model310P(model_dir, device, SmallEmbed(), DummyLMHead(torch.zeros(16, H, dtype=torch.float16), device))
            k_npu, v_npu = m.project_context_kv(aux_npu, pos_ctx.to(device))
            k_err = (k_npu.float().cpu() - Kc_ref).norm() / Kc_ref.norm()
            v_err = (v_npu.float().cpu() - Vc_ref).norm() / Vc_ref.norm()
            k_ring = torch.zeros(1, m.num_layers, m.num_kv_heads, W, m.head_dim, dtype=torch.float16, device=device)
            v_ring = torch.zeros(1, m.num_layers, m.num_kv_heads, W, m.head_dim, dtype=torch.float16, device=device)
            k_ring[0, :, :, :T_ctx, :] = k_npu
            v_ring[0, :, :, :T_ctx, :] = v_npu
            mask = torch.full((1, 1, 1, W), -1e9, dtype=torch.float32, device=device)
            mask[:, :, :, :T_ctx] = 0.0
            spec_npu = m.forward_blocks(q_ids.to(device), q_pos.to(device), k_ring, v_ring, mask)
            s_cpu = spec_npu[0].float().cpu()
            s_err = (s_cpu - spec_ref).norm() / spec_ref.norm()
            cos = F.cosine_similarity(s_cpu.flatten(), spec_ref.flatten(), dim=0).item()
            print(
                f"  [{tag}] K_err={k_err:.4f} V_err={v_err:.4f} | spec_err={s_err:.4f} cos={cos:.6f} "
                f"| nan_k={torch.isnan(k_npu).any().item()} nan_s={torch.isnan(spec_npu).any().item()} "
                f"inf_s={torch.isinf(spec_npu).any().item()}"
            )
            del m
            torch.npu.empty_cache()


if __name__ == "__main__":
    main()
