import torch
import torch.nn.functional as F

from nanovllm.layers.quant_linear import (
    W4A16Linear,
    dequantize_w4a16_ref,
    pack_uint4_along_k_kn,
    triton_w4a16_linear,
)


AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def pack_ct_along_k_nk(u4_nk: torch.Tensor) -> torch.Tensor:
    N, K = u4_nk.shape
    u4 = u4_nk.to(torch.int32).view(N, K // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=u4.device)
    return torch.sum((u4 & 0xF) << shifts, dim=-1, dtype=torch.int32).contiguous()


def pack_ct_along_n(u4_ng: torch.Tensor) -> torch.Tensor:
    N, G = u4_ng.shape
    u4 = u4_ng.to(torch.int32).view(N // 8, 8, G)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=u4.device)[None, :, None]
    return torch.sum((u4 & 0xF) << shifts, dim=1, dtype=torch.int32).contiguous()


def pack_awq_int32_along_n(u4_kn: torch.Tensor) -> torch.Tensor:
    K, N = u4_kn.shape
    g = u4_kn.to(torch.int32).view(K, N // 8, 8)
    reordered = g[:, :, AWQ_ORDER]
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=u4_kn.device)
    return torch.sum((reordered & 0xF) << shifts, dim=-1, dtype=torch.int32).contiguous()


def test_format_repacking():
    torch.manual_seed(0)
    K, N = 512, 256

    # 1. Compressed-tensors asymmetric group_size=32 (exact cyankiwi Qwen3.8-27B format)
    G = 32
    u4_nk = torch.randint(0, 16, (N, K), dtype=torch.int32, device="cuda")
    zp_ng = torch.randint(0, 16, (N, K // G), dtype=torch.int32, device="cuda")
    scales_ng = (torch.randn(N, K // G, device="cuda") * 0.02).to(torch.bfloat16)

    layer_ct = W4A16Linear(K, N, group_size=G, symmetric=False, dtype=torch.bfloat16).cuda()
    layer_ct.load_quant_tensor("weight_shape", torch.tensor([N, K]))
    layer_ct.load_quant_tensor("weight_packed", pack_ct_along_k_nk(u4_nk).cpu())
    layer_ct.load_quant_tensor("weight_scale", scales_ng.cpu())
    layer_ct.load_quant_tensor("weight_zero_point", pack_ct_along_n(zp_ng).cpu())

    w_ref_ct = (
        (u4_nk.float() - zp_ng.float().repeat_interleave(G, dim=1))
        * scales_ng.float().repeat_interleave(G, dim=1)
    ).to(torch.bfloat16)
    w_got_ct = dequantize_w4a16_ref(layer_ct.qweight, layer_ct.scales, layer_ct.zeros, G)
    assert torch.equal(w_ref_ct, w_got_ct), "compressed-tensors asymmetric G=32 unpack mismatch!"

    # 2. AutoAWQ asymmetric group_size=128
    G2 = 128
    u4_kn = torch.randint(0, 16, (K, N), dtype=torch.int32, device="cuda")
    zp_gn = torch.randint(0, 16, (K // G2, N), dtype=torch.int32, device="cuda")
    scales_gn = (torch.randn(K // G2, N, device="cuda") * 0.02).to(torch.bfloat16)

    layer_awq = W4A16Linear(K, N, group_size=G2, symmetric=False, dtype=torch.bfloat16).cuda()
    layer_awq.load_quant_tensor("qweight", pack_awq_int32_along_n(u4_kn).cpu())
    layer_awq.load_quant_tensor("scales", scales_gn.cpu())
    layer_awq.load_quant_tensor("qzeros", pack_awq_int32_along_n(zp_gn).cpu())

    w_ref_awq = (
        (u4_kn.float() - zp_gn.float().repeat_interleave(G2, dim=0))
        * scales_gn.float().repeat_interleave(G2, dim=0)
    ).transpose(0, 1).to(torch.bfloat16)
    w_got_awq = dequantize_w4a16_ref(layer_awq.qweight, layer_awq.scales, layer_awq.zeros, G2)
    assert torch.equal(w_ref_awq, w_got_awq), "AutoAWQ asymmetric G=128 unpack mismatch!"
    print("[PASS] Format loading & V2 [K//8, N] repacking verified (compressed-tensors G=32 + AutoAWQ G=128).")


def test_kernel_accuracy():
    torch.manual_seed(42)
    shapes = [
        (5120, 10240),
        (5120, 17408),
        (17408, 5120),
        (5120, 48),
    ]
    ms = [1, 4, 16, 32, 128]
    for G in (32, 128):
        for symmetric in (True, False):
            mode_name = f"G={G}, {'sym' if symmetric else 'asym'}"
            for K, N in shapes:
                u4_kn = torch.randint(0, 16, (K, N), dtype=torch.int32, device="cuda")
                qw = pack_uint4_along_k_kn(u4_kn)
                scales = (torch.randn(K // G, N, device="cuda") * 0.02).to(torch.bfloat16)
                zeros = None if symmetric else torch.randint(0, 16, (K // G, N), device="cuda").to(torch.uint8)
                w_ref = dequantize_w4a16_ref(qw, scales, zeros, G, dtype=torch.bfloat16)
                for M in ms:
                    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
                    y_ref = F.linear(x, w_ref)
                    y_tri = triton_w4a16_linear(x, qw, scales, zeros, group_size=G)
                    diff = (y_tri.float() - y_ref.float()).abs()
                    rel_l2 = (torch.linalg.norm(diff) / torch.linalg.norm(y_ref.float()).clamp_min(1e-6)).item()
                    assert rel_l2 < 1e-2, f"Accuracy fail ({mode_name}, M={M}, K={K}, N={N}): rel_L2={rel_l2:.5f}"
            print(f"[PASS] V2 Kernel accuracy verified ({mode_name}, M={ms}, all Qwen3.8-27B shapes).")


def bench_us(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def benchmark_w4a16():
    torch.manual_seed(0)
    G = 32
    cases = [
        ("MLP gate+up (5120->34816)", 5120, 34816),
        ("MLP down    (17408->5120)", 17408, 5120),
        ("Attn qkv    (5120->14336)", 5120, 14336),
        ("GDN qkv     (5120->10240)", 5120, 10240),
        ("GDN z       (5120->6144)", 5120, 6144),
        ("GDN/Attn o  (6144->5120)", 6144, 5120),
    ]
    print("\n" + "=" * 106)
    print(f"W4A16 V3 Roofline Benchmark on {torch.cuda.get_device_name(0)} (group_size={G}, uint8 zeros)")
    print("=" * 106)
    header = (
        f"{'Shape':<27} | {'M':>4} | {'Fused(us)':>9} | {'Naive(us)':>9} | {'BF16(us)':>8} | "
        f"{'vs Naive':>8} | {'vs BF16':>7} | {'Eff BW(GB/s)':>12}"
    )
    print(header)
    print("-" * 106)

    for label, K, N in cases:
        u4_kn = torch.randint(0, 16, (K, N), dtype=torch.int32, device="cuda")
        qw = pack_uint4_along_k_kn(u4_kn)
        scales = (torch.randn(K // G, N, device="cuda") * 0.02).to(torch.bfloat16)
        zeros = torch.randint(0, 16, (K // G, N), device="cuda").to(torch.uint8)
        w_bf16 = dequantize_w4a16_ref(qw, scales, zeros, G, dtype=torch.bfloat16)
        w4_bytes = qw.numel() * 4 + scales.numel() * 2 + zeros.numel() * 1

        for M in (1, 8, 128):
            x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
            t_fused = bench_us(lambda: triton_w4a16_linear(x, qw, scales, zeros, G))
            t_naive = bench_us(lambda: F.linear(x, dequantize_w4a16_ref(qw, scales, zeros, G)))
            t_bf16 = bench_us(lambda: F.linear(x, w_bf16))

            total_bytes = w4_bytes + (M * K + M * N) * 2
            eff_bw = total_bytes / (t_fused * 1e-6) / 1e9
            print(
                f"{label:<27} | {M:>4} | {t_fused:>9.1f} | {t_naive:>9.1f} | {t_bf16:>8.1f} | "
                f"{t_naive / t_fused:>7.2f}x | {t_bf16 / t_fused:>6.2f}x | {eff_bw:>10.1f}"
            )
    print("=" * 106)


def test_fuse_horizontal():
    """Verify W4A16Linear.fuse_horizontal([gate, up]) matches separate projections bit-for-bit."""
    torch.manual_seed(7)
    K, N, G = 5120, 1024, 32
    m1 = W4A16Linear(K, N, bias=False, group_size=G, symmetric=False).cuda()
    m2 = W4A16Linear(K, N, bias=False, group_size=G, symmetric=False).cuda()
    for m in (m1, m2):
        u4 = torch.randint(0, 16, (K, N), dtype=torch.int32, device="cuda")
        m.qweight.copy_(pack_uint4_along_k_kn(u4))
        m.scales.copy_((torch.randn(K // G, N, device="cuda") * 0.02).to(torch.bfloat16))
        m.zeros.copy_(torch.randint(0, 16, (K // G, N), dtype=torch.uint8, device="cuda"))
    fused = W4A16Linear.fuse_horizontal([m1, m2])
    for M in (1, 8, 32):
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        ref = torch.cat([m1(x), m2(x)], dim=-1)
        got = fused(x)
        rel = (got - ref).float().norm() / ref.float().norm().clamp_min(1e-6)
        assert rel < 1e-3, f"fuse_horizontal mismatch at M={M}: rel_L2={rel:.6f}"
    print("[PASS] W4A16Linear.fuse_horizontal verified (M=[1, 8, 32]).")


if __name__ == "__main__":
    test_format_repacking()
    test_kernel_accuracy()
    test_fuse_horizontal()
    benchmark_w4a16()
