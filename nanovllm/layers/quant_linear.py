import json
import os
import re
from glob import glob
import torch
from torch import nn
import triton
import triton.language as tl
from safetensors import safe_open


AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
QUANT_TENSOR_SUFFIXES = (
    "weight_packed",
    "weight_scale",
    "weight_zero_point",
    "weight_shape",
    "qweight",
    "scales",
    "qzeros",
)


def scan_quantized_modules(
    model_path: str,
    prefix_remap: tuple[tuple[str, str], ...] = (("model.language_model.", "model."),),
) -> set[str]:
    """Scan checkpoint keys to find the exact set of quantized linear module names."""
    keys: list[str] = []
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            keys = list(json.load(f).get("weight_map", {}).keys())
    else:
        for file in sorted(glob(os.path.join(model_path, "*.safetensors"))):
            with safe_open(file, "pt", "cpu") as sf:
                keys.extend(sf.keys())

    quant_modules: set[str] = set()
    for k in keys:
        if not (k.endswith(".weight_packed") or k.endswith(".qweight")):
            continue
        mapped = k
        for old_p, new_p in prefix_remap:
            if mapped.startswith(old_p):
                mapped = new_p + mapped[len(old_p):]
                break
        quant_modules.add(mapped.rsplit(".", 1)[0])
    return quant_modules


def parse_quant_config(hf_config) -> dict | None:
    """Normalize compressed-tensors / AWQ quantization_config into a unified dict."""
    qcfg = getattr(hf_config, "quantization_config", None)
    if not isinstance(qcfg, dict):
        return None
    quant_method = (qcfg.get("quant_method") or "").lower()
    if quant_method == "compressed-tensors":
        groups = qcfg.get("config_groups") or {}
        group0 = next(iter(groups.values()), {})
        weights = group0.get("weights") or {}
        num_bits = int(weights.get("num_bits", 4))
        if num_bits != 4:
            return None
        return dict(
            method="compressed-tensors",
            bits=4,
            group_size=int(weights.get("group_size") or 128),
            symmetric=bool(weights.get("symmetric", True)),
            ignore=list(qcfg.get("ignore") or []),
        )
    if quant_method == "awq":
        num_bits = int(qcfg.get("bits", 4))
        if num_bits != 4:
            return None
        ignore = list(qcfg.get("modules_to_not_convert") or [])
        return dict(
            method="awq",
            bits=4,
            group_size=int(qcfg.get("group_size") or 128),
            symmetric=not bool(qcfg.get("zero_point", True)),
            ignore=ignore,
        )
    return None


def is_module_quantized(module_name: str, quant_cfg: dict | None) -> bool:
    if quant_cfg is None:
        return False
    candidates = [module_name]
    if module_name.startswith("model."):
        candidates.append("model.language_model." + module_name[len("model."):])
    for pattern in quant_cfg.get("ignore", []):
        if pattern.startswith("re:"):
            if any(re.search(pattern[3:], c) for c in candidates):
                return False
        else:
            for c in candidates:
                if c == pattern or c.endswith("." + pattern):
                    return False
    return True


def pack_uint4_along_k_kn(u4_kn: torch.Tensor) -> torch.Tensor:
    """Pack [K, N] uint4 values in [0..15] along K into coalesced V2 layout [K // 8, N] int32."""
    K, N = u4_kn.shape
    assert K % 8 == 0
    u4 = u4_kn.to(torch.int32).view(K // 8, 8, N)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=u4.device)[None, :, None]
    return torch.sum((u4 & 0xF) << shifts, dim=1, dtype=torch.int32).contiguous()


def unpack_awq_int32_along_n(packed: torch.Tensor) -> torch.Tensor:
    """Unpack AWQ [rows, N // 8] int32 (interleaved order) -> [rows, N] int32 in [0..15]."""
    rows, packed_n = packed.shape
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    unpacked = (packed[:, :, None] >> shifts[None, None, :]) & 0xF
    unpacked = unpacked[:, :, AWQ_REVERSE_ORDER]
    return unpacked.reshape(rows, packed_n * 8)


def unpack_ct_int32(packed: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Unpack compressed-tensors sequential int4 packed int32 along `dim`."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    if dim in (-1, 1):
        rows, cols = packed.shape
        out = (packed[:, :, None] >> shifts[None, None, :]) & 0xF
        return out.reshape(rows, cols * 8)
    rows, cols = packed.shape
    out = (packed[:, None, :] >> shifts[None, :, None]) & 0xF
    return out.reshape(rows * 8, cols)


def dequantize_w4a16_ref(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pure PyTorch reference dequantization for V2 coalesced layout.

    Args:
        qweight: [K // 8, N] int32 (8 consecutive K nibbles packed per int32, contiguous along N)
        scales:  [K // group_size, N]
        zeros:   None (symmetric zp=8) or [K // group_size, N] uint8
    Returns:
        weight:  [N, K] in `dtype` (ready for F.linear(x, weight))
    """
    K_packed, N = qweight.shape
    K = K_packed * 8
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)[None, :, None]
    u4_kn = ((qweight[:, None, :] >> shifts) & 0xF).reshape(K, N).float()
    if zeros is None:
        q_kn = u4_kn - 8.0
    else:
        zp_kn = zeros.float().repeat_interleave(group_size, dim=0)
        q_kn = u4_kn - zp_kn
    s_kn = scales.float().repeat_interleave(group_size, dim=0)
    return (q_kn * s_kn).transpose(0, 1).contiguous().to(dtype)


@triton.jit
def _w4a16_gemv_m1_v2_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    out_partial_ptr,
    N,
    K,
    stride_qwk,
    stride_qwn,
    stride_sk,
    stride_sn,
    stride_zk,
    stride_zn,
    stride_out_k,
    stride_out_n,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
):
    """V2 Coalesced Split-K W4A16 GEMV for M=1 decode.

    Key optimizations over V1:
      - Weights stored as [K // 8, N]: threads in a warp load contiguous N (128B coalesced HBM transactions).
      - Each int32 word is loaded ONCE (eliminates V1's 8x redundant LDG instruction throttle).
      - Fixed 32-element K tile aligns cleanly with both group_size=32 and group_size=128 (1 scalar group index).
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # Process K in groups of 32 elements (= 4 packed int32 rows).
    num_k32 = K // 32
    k32_per_split = tl.cdiv(num_k32, SPLIT_K)
    k32_start = pid_k * k32_per_split
    k32_end = tl.minimum(k32_start + k32_per_split, num_k32)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k32_idx in range(k32_start, k32_end):
        k_base = k32_idx * 32
        g = k_base // GROUP_SIZE
        s = tl.load(scales_ptr + g * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        if HAS_ZEROS:
            z = tl.load(zeros_ptr + g * stride_zk + offs_n * stride_zn, mask=n_mask, other=0).to(tl.float32)
        else:
            z = 8.0

        # Accumulate 4 packed int32 rows (32 K elements) in registers before scaling by group scale.
        group_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_sum = 0.0
        for p_off in tl.static_range(0, 4):
            kp = k32_idx * 4 + p_off
            packed = tl.load(qw_ptr + kp * stride_qwk + offs_n * stride_qwn, mask=n_mask, other=0)
            k0 = k_base + p_off * 8
            for bit_i in tl.static_range(0, 8):
                xv = tl.load(x_ptr + k0 + bit_i).to(tl.float32)
                q = ((packed >> (bit_i * 4)) & 0xF).to(tl.float32)
                group_acc += q * xv
                x_sum += xv

        # Algebraic factorization: sum((q - z) * s * x) = (sum(q * x) - z * sum(x)) * s
        # Saves 32 vector subtractions + 32 vector multiplies per group!
        acc += (group_acc - z * x_sum) * s

    tl.store(out_partial_ptr + pid_k * stride_out_k + offs_n * stride_out_n, acc, mask=n_mask)


@triton.jit
def _w4a16_gemv_m1_v3_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    out_ptr,
    N,
    K,
    stride_qwk,
    stride_qwn,
    stride_sk,
    stride_sn,
    stride_zk,
    stride_zn,
    stride_out_k,
    stride_out_n,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
):
    """V3 Vectorized Coalesced W4A16 GEMV for M=1 decode.

    Key optimizations over V2:
      - Replaces V2's 32 nested scalar activation loads with ONE vectorized 32-element `x_vec` load
        and ONE 2D coalesced [4, BLOCK_N] int32 weight load per 32-element K tile (18x fewer LDG ops),
        enabling clean 3-stage software pipelining (`num_stages=3`).
      - When `SPLIT_K == 1` (e.g. fused gate_up_proj N=34816 with 544 CTAs across 128 SMs), writes
        directly to bf16 output with ZERO partial buffer allocation and ZERO reduction kernel launch.
      - Keeps V2's algebraic factorization: sum((q - z) * s * x) = (sum(q * x) - z * sum(x)) * s.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    num_k32 = K // 32
    k32_per_split = tl.cdiv(num_k32, SPLIT_K)
    k32_start = pid_k * k32_per_split
    k32_end = tl.minimum(k32_start + k32_per_split, num_k32)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = (tl.arange(0, 8) * 4)[None, :, None]  # [1, 8, 1]
    offs_4 = tl.arange(0, 4)
    offs_32 = tl.arange(0, 32)

    for k32_idx in range(k32_start, k32_end):
        k_base = k32_idx * 32
        # 1. Single vectorized activation load [32]
        x_vec = tl.load(x_ptr + k_base + offs_32).to(tl.float32)
        x_sum = tl.sum(x_vec, axis=0)

        # 2. Single coalesced 2D weight load [4, BLOCK_N]
        offs_kp = k32_idx * 4 + offs_4
        packed = tl.load(
            qw_ptr + offs_kp[:, None] * stride_qwk + offs_n[None, :] * stride_qwn,
            mask=n_mask[None, :],
            other=0,
        )

        # 3. Unpack 32 nibbles in registers -> [32, BLOCK_N] + vectorized dot
        q = ((packed[:, None, :] >> shifts) & 0xF).to(tl.float32)
        q = tl.reshape(q, (32, BLOCK_N))
        group_acc = tl.sum(q * x_vec[:, None], axis=0)

        # 4. Algebraic factorization per 32-element group
        g = k_base // GROUP_SIZE
        s = tl.load(scales_ptr + g * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        if HAS_ZEROS:
            z = tl.load(zeros_ptr + g * stride_zk + offs_n * stride_zn, mask=n_mask, other=0.0).to(tl.float32)
        else:
            z = 8.0
        acc += (group_acc - z * x_sum) * s

    if SPLIT_K == 1:
        tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)
    else:
        tl.store(out_ptr + pid_k * stride_out_k + offs_n * stride_out_n, acc, mask=n_mask)


@triton.jit
def _splitk_reduce_v3_kernel(
    partial_ptr,
    out_ptr,
    N,
    stride_pk,
    stride_pn,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused Split-K FP32->BF16 reduction replacing PyTorch's separate reduce_kernel + cast."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(0, SPLIT_K):
        acc += tl.load(partial_ptr + k * stride_pk + offs_n * stride_pn, mask=n_mask, other=0.0)
    tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _w4a16_matmul_v2_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_qwk,
    stride_qwn,
    stride_sk,
    stride_sn,
    stride_zk,
    stride_zn,
    stride_om,
    stride_on,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
):
    """V2 Coalesced W4A16 Tiled GEMM for M>1 (Batch Decode & Prefill).

    Key optimizations over V1:
      - Loads [4, BLOCK_N] int32 once per 32-element K tile (8x fewer LDG instructions).
      - Unpacks directly to [32, BLOCK_N] in-place (eliminates V1's tl.trans(w) register shuffle).
      - BLOCK_K=32 aligns with both group_size=32 and group_size=128 (single 1D scale/zero load per tile).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    shifts = (tl.arange(0, 8) * 4)[None, :, None]  # [1, 8, 1]

    for k32_idx in range(0, K // 32):
        k_base = k32_idx * 32
        offs_k = k_base + tl.arange(0, 32)
        a_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)

        offs_kp = k32_idx * 4 + tl.arange(0, 4)
        qw_ptrs = qw_ptr + offs_kp[:, None] * stride_qwk + offs_n[None, :] * stride_qwn
        packed = tl.load(qw_ptrs, mask=n_mask[None, :], other=0)  # [4, BLOCK_N]

        q = ((packed[:, None, :] >> shifts) & 0xF)  # [4, 8, BLOCK_N]
        q = tl.reshape(q, (32, BLOCK_N)).to(tl.float32)

        g = k_base // GROUP_SIZE
        s = tl.load(scales_ptr + g * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        if HAS_ZEROS:
            z = tl.load(zeros_ptr + g * stride_zk + offs_n * stride_zn, mask=n_mask, other=0).to(tl.float32)[None, :]
            b = ((q - z) * s).to(a.dtype)
        else:
            b = ((q - 8.0) * s).to(a.dtype)

        acc = tl.dot(a, b, acc)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def triton_w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    group_size: int = 128,
) -> torch.Tensor:
    """Dispatch V2 coalesced W4A16 linear between M=1 Split-K GEMV and M>1 Tensor-Core GEMM."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x_2d = x.reshape(-1, K)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    K_packed, N = qweight.shape
    assert K_packed * 8 == K and K % 32 == 0, f"Invalid shape: x K={K}, qweight={tuple(qweight.shape)}"
    assert group_size % 32 == 0, f"V2 kernel requires group_size multiple of 32, got {group_size}"

    has_zeros = zeros is not None
    zeros_arg = zeros if has_zeros else scales
    stride_zk = zeros_arg.stride(0)
    stride_zn = zeros_arg.stride(1)

    if M == 1:
        BLOCK_N = 64 if N >= 64 else 16
        # Wave-quantized Split-K for SM89 (128 SMs): pick exact 128-SM multiples to avoid tail waves!
        #   N >= 16384 (e.g. fused gate_up 34816 -> 544 CTAs): SPLIT_K=1 (zero reduce launch)
        #   N <= 5120  (80 CTAs, e.g. down/out/o_proj)       : SPLIT_K=8 -> 640 CTAs = exact 5.0 waves
        #   N <= 8192  (96 CTAs, e.g. GDN in_proj_z 6144)    : SPLIT_K=4 -> 384 CTAs = exact 3.0 waves
        #   otherwise  (160-224 CTAs, e.g. GDN/Attn qkv)     : SPLIT_K=2 -> 320-448 CTAs
        if N >= 16384:
            SPLIT_K = 1
        elif N <= 5120 and K >= 4096:
            SPLIT_K = 8
        elif N <= 8192 and K >= 2048:
            SPLIT_K = 4
        else:
            SPLIT_K = 2

        if SPLIT_K == 1:
            out_2d = torch.empty((1, N), dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(N, BLOCK_N), 1)
            _w4a16_gemv_m1_v3_kernel[grid](
                x_2d,
                qweight,
                scales,
                zeros_arg,
                out_2d,
                N,
                K,
                qweight.stride(0),
                qweight.stride(1),
                scales.stride(0),
                scales.stride(1),
                stride_zk,
                stride_zn,
                out_2d.stride(0),
                out_2d.stride(1),
                GROUP_SIZE=group_size,
                BLOCK_N=BLOCK_N,
                SPLIT_K=1,
                HAS_ZEROS=has_zeros,
                num_warps=4,
                num_stages=2,
            )
        else:
            out_partial = torch.empty((SPLIT_K, N), dtype=torch.float32, device=x.device)
            grid = (triton.cdiv(N, BLOCK_N), SPLIT_K)
            _w4a16_gemv_m1_v3_kernel[grid](
                x_2d,
                qweight,
                scales,
                zeros_arg,
                out_partial,
                N,
                K,
                qweight.stride(0),
                qweight.stride(1),
                scales.stride(0),
                scales.stride(1),
                stride_zk,
                stride_zn,
                out_partial.stride(0),
                out_partial.stride(1),
                GROUP_SIZE=group_size,
                BLOCK_N=BLOCK_N,
                SPLIT_K=SPLIT_K,
                HAS_ZEROS=has_zeros,
                num_warps=4,
                num_stages=2,
            )
            out_2d = torch.empty((1, N), dtype=x.dtype, device=x.device)
            RED_BN = 256 if N >= 256 else 64
            _splitk_reduce_v3_kernel[(triton.cdiv(N, RED_BN),)](
                out_partial,
                out_2d,
                N,
                out_partial.stride(0),
                out_partial.stride(1),
                SPLIT_K=SPLIT_K,
                BLOCK_N=RED_BN,
                num_warps=4,
            )
    else:
        if M <= 16:
            BLOCK_M, BLOCK_N, num_warps = 16, 64, 4
        elif M <= 32:
            BLOCK_M, BLOCK_N, num_warps = 32, 64, 4
        else:
            BLOCK_M, BLOCK_N, num_warps = 64, 64, 4
        out_2d = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _w4a16_matmul_v2_kernel[grid](
            x_2d,
            qweight,
            scales,
            zeros_arg,
            out_2d,
            M,
            N,
            K,
            x_2d.stride(0),
            x_2d.stride(1),
            qweight.stride(0),
            qweight.stride(1),
            scales.stride(0),
            scales.stride(1),
            stride_zk,
            stride_zn,
            out_2d.stride(0),
            out_2d.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            HAS_ZEROS=has_zeros,
            num_warps=num_warps,
            num_stages=3,
        )

    return out_2d.reshape(*orig_shape[:-1], N)


class W4A16Linear(nn.Module):
    """Unified 4-bit weight / 16-bit activation linear layer with V2 coalesced [K//8, N] layout."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        group_size: int = 128,
        symmetric: bool = True,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert input_size % 32 == 0, f"W4A16Linear requires input_size % 32 == 0, got {input_size}"
        assert input_size % group_size == 0, f"input_size ({input_size}) must be divisible by group_size ({group_size})"
        self.input_size = input_size
        self.output_size = output_size
        self.group_size = group_size
        self.symmetric = symmetric
        self.num_groups = input_size // group_size
        scale_dtype = dtype or torch.get_default_dtype()

        # V2 Coalesced on-GPU layout (contiguous along N for 128B warp coalesced loads):
        #   qweight: [input_size // 8, output_size] int32
        #   scales:  [input_size // group_size, output_size] bf16/fp16
        #   zeros:   None (symmetric zp=8) or [input_size // group_size, output_size] uint8 (saves 50% VRAM vs bf16!)
        self.register_buffer(
            "qweight",
            torch.empty(input_size // 8, output_size, dtype=torch.int32),
        )
        self.register_buffer(
            "scales",
            torch.empty(self.num_groups, output_size, dtype=scale_dtype),
        )
        if not symmetric:
            self.register_buffer(
                "zeros",
                torch.empty(self.num_groups, output_size, dtype=torch.uint8),
            )
        else:
            self.register_buffer("zeros", None)

        if bias:
            self.bias = nn.Parameter(torch.empty(output_size, dtype=scale_dtype))
        else:
            self.register_parameter("bias", None)

    def load_quant_tensor(self, suffix: str, tensor: torch.Tensor) -> None:
        """Load either compressed-tensors or AutoAWQ checkpoint tensor into V2 [K//8, N] GPU layout."""
        device = self.qweight.device
        if suffix == "weight_shape":
            shape_vals = tensor.tolist()
            assert list(shape_vals) == [self.output_size, self.input_size], (
                f"weight_shape mismatch: checkpoint={shape_vals}, layer=[{self.output_size}, {self.input_size}]"
            )
            return

        if suffix == "weight_packed":
            # compressed-tensors: [N, K // 8] int32 -> unpack to [N, K] -> transpose & repack to [K // 8, N] on GPU
            assert tuple(tensor.shape) == (self.output_size, self.input_size // 8), (
                f"unexpected weight_packed shape {tuple(tensor.shape)}, expected {(self.output_size, self.input_size // 8)}"
            )
            u4_nk = unpack_ct_int32(tensor.to(device=device, dtype=torch.int32), dim=1)  # [N, K]
            repacked = pack_uint4_along_k_kn(u4_nk.transpose(0, 1).contiguous())          # [K // 8, N]
            self.qweight.copy_(repacked)
            return

        if suffix == "weight_scale":
            t = tensor.to(device=device)
            if tuple(t.shape) == (self.output_size, self.num_groups):
                self.scales.copy_(t.transpose(0, 1).contiguous().to(dtype=self.scales.dtype))
            elif tuple(t.shape) == (self.num_groups, self.output_size):
                self.scales.copy_(t.to(dtype=self.scales.dtype))
            else:
                raise ValueError(f"unexpected weight_scale shape {tuple(t.shape)}")
            return

        if suffix == "weight_zero_point":
            if self.zeros is None:
                self.register_buffer(
                    "zeros",
                    torch.empty(self.num_groups, self.output_size, dtype=torch.uint8, device=device),
                )
            t = tensor.to(device=device)
            if tuple(t.shape) == (self.output_size, self.num_groups):
                zp_nk = t
            elif t.dtype == torch.int32 and tuple(t.shape) == (self.output_size, self.num_groups // 8):
                zp_nk = unpack_ct_int32(t, dim=1)
            elif t.dtype == torch.int32 and tuple(t.shape) == (self.output_size // 8, self.num_groups):
                zp_nk = unpack_ct_int32(t, dim=0)
            else:
                raise ValueError(f"unexpected weight_zero_point shape {tuple(t.shape)} dtype={t.dtype}")
            self.zeros.copy_(zp_nk.transpose(0, 1).contiguous().to(dtype=torch.uint8))
            return

        if suffix == "qweight":
            # Standard AWQ: [K, N // 8] int32 (interleaved along N) -> unpack [K, N] -> repack [K // 8, N]
            assert tuple(tensor.shape) == (self.input_size, self.output_size // 8), (
                f"unexpected AWQ qweight shape {tuple(tensor.shape)}, expected {(self.input_size, self.output_size // 8)}"
            )
            u4_kn = unpack_awq_int32_along_n(tensor.to(device=device, dtype=torch.int32))  # [K, N]
            self.qweight.copy_(pack_uint4_along_k_kn(u4_kn))
            return

        if suffix == "scales":
            t = tensor.to(device=device)
            if tuple(t.shape) == (self.num_groups, self.output_size):
                self.scales.copy_(t.to(dtype=self.scales.dtype))
            elif tuple(t.shape) == (self.output_size, self.num_groups):
                self.scales.copy_(t.transpose(0, 1).contiguous().to(dtype=self.scales.dtype))
            else:
                raise ValueError(f"unexpected AWQ scales shape {tuple(t.shape)}")
            return

        if suffix == "qzeros":
            if self.zeros is None:
                self.register_buffer(
                    "zeros",
                    torch.empty(self.num_groups, self.output_size, dtype=torch.uint8, device=device),
                )
            assert tuple(tensor.shape) == (self.num_groups, self.output_size // 8), (
                f"unexpected AWQ qzeros shape {tuple(tensor.shape)}"
            )
            zp_gn = unpack_awq_int32_along_n(tensor.to(device=device, dtype=torch.int32))
            self.zeros.copy_(zp_gn.to(dtype=torch.uint8))
            return

        if suffix == "bias":
            assert self.bias is not None
            self.bias.data.copy_(tensor.to(device=device, dtype=self.bias.dtype))
            return

        raise ValueError(f"Unsupported W4A16Linear tensor suffix: {suffix!r}")

    @classmethod
    def fuse_horizontal(cls, layers: list["W4A16Linear"]) -> "W4A16Linear":
        """Horizontally fuse multiple W4A16Linear layers sharing the same input (e.g. gate + up)."""
        assert len(layers) >= 2
        ref = layers[0]
        device = ref.qweight.device
        dtype = ref.scales.dtype
        has_bias = ref.bias is not None
        has_zeros = ref.zeros is not None
        for m in layers[1:]:
            assert m.input_size == ref.input_size
            assert m.group_size == ref.group_size
            assert m.symmetric == ref.symmetric
            assert (m.bias is not None) == has_bias
            assert (m.zeros is not None) == has_zeros

        total_out = sum(m.output_size for m in layers)
        fused = cls(
            input_size=ref.input_size,
            output_size=total_out,
            bias=has_bias,
            group_size=ref.group_size,
            symmetric=ref.symmetric,
        ).to(device=device)
        fused.qweight.copy_(torch.cat([m.qweight for m in layers], dim=1).contiguous())
        fused.scales.copy_(torch.cat([m.scales for m in layers], dim=1).to(dtype=dtype).contiguous())
        if has_zeros:
            fused.register_buffer(
                "zeros",
                torch.cat([m.zeros for m in layers], dim=1).contiguous(),
            )
        if has_bias:
            fused.bias.data.copy_(torch.cat([m.bias.data for m in layers], dim=0).contiguous())
        return fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = triton_w4a16_linear(x, self.qweight, self.scales, self.zeros, self.group_size)
        if self.bias is not None:
            out = out + self.bias
        return out
