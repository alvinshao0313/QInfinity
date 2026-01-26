import torch
import logging
import json
import os
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from types import MethodType
from infinity.models.basic import (apply_rotary_emb, flash_attn_func, slow_attn,
                                   flash_attn_varlen_kvpacked_func)


def cleanup_memory(verbos=True) -> None:
    """Run GC and clear GPU memory."""
    import gc
    import inspect
    caller_name = ''
    try:
        caller_name = f' (from {inspect.stack()[1].function})'
    except (ValueError, KeyError):
        pass

    def total_reserved_mem() -> int:
        return sum(torch.cuda.memory_reserved(device=i) for i in range(torch.cuda.device_count()))

    memory_before = total_reserved_mem()

    # gc.collect and empty cache are necessary to clean up GPU memory if the model was distributed
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        memory_after = total_reserved_mem()
        if verbos:
            logging.info(
                f"GPU memory{caller_name}: {memory_before / (1024 ** 3):.2f} -> {memory_after / (1024 ** 3):.2f} GB"
                f" ({(memory_after - memory_before) / (1024 ** 3):.2f} GB)"
            )


class Quant_Config:
    def __init__(self,
                 w_bits: int = 8, a_bits: int = 8,
                 a_groupsize: int = -1, w_groupsize: int = -1,
                 a_asym: bool = False, w_asym: bool = False,
                 a_clip_ratio: float = 1., w_clip: bool = True,
                 a_residual: bool = False, w_rtn: bool = True,
                 a_bits_down_proj: Optional[int] = None, w_bits_down_proj: Optional[int] = None,
                 w_static_groups: bool = False,
                 percdamp: float = 0.01, act_order: bool = False,
                 cali_scales: list[int] = [1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64],
                 real_quant: bool = False,
                 cali_datasets: str = "playgroundai/MJHQ-30K",
                 cali_num_samples: int = 128,
                 category: str = "people",
                 **kwargs
                 ):
        # __init__ stays simple and only supports kwargs. For file-based init use Quant_Config.from_file(path).

        self.w_bits = w_bits
        self.a_bits = a_bits
        self.a_groupsize = a_groupsize
        self.w_groupsize = w_groupsize
        self.a_asym = a_asym
        self.w_asym = w_asym
        self.a_clip_ratio = a_clip_ratio
        self.w_clip = w_clip
        self.a_residual = a_residual
        self.w_rtn = w_rtn
        self.a_bits_down_proj = a_bits_down_proj
        self.w_bits_down_proj = w_bits_down_proj
        self.w_static_groups = w_static_groups
        self.percdamp = percdamp
        self.act_order = act_order
        self.cali_scales = cali_scales
        self.real_quant = real_quant
        self.cali_datasets = cali_datasets
        self.cali_num_samples = cali_num_samples
        self.category = category
        for k, v in kwargs.items():
            setattr(self, k, v)

    @classmethod
    def from_file(cls, path: str):
        """Create a Quant_Config from a JSON file path.

        Examples:
            Quant_Config.from_file('/path/to/quant_config.json')
        """
        try:
            with open(os.path.expanduser(path), 'r') as fh:
                cfg = json.load(fh)
            print(f"Loaded quant config from {path}: {cfg}")
        except Exception as e:
            logging.error(f"Failed to read json config from {path}: {e}")
            cfg = {}
        # Mandatory keys
        required_keys = {'w_bits', 'a_bits', 'a_groupsize', 'w_groupsize', 'a_asym', 'w_asym',
                         'a_clip_ratio', 'w_clip', 'a_residual', 'w_rtn', 'a_bits_down_proj',
                         'w_bits_down_proj', 'w_static_groups', 'percdamp', 'act_order',
                         'cali_scales', 'real_quant', 'cali_datasets', 'cali_num_samples', 'category'}

        missing_keys = required_keys - cfg.keys()
        if missing_keys:
            raise ValueError(f"Missing required keys in config file {path}: {missing_keys}")

        # Instantiate using all keys in cfg (extra keys go to kwargs in __init__)
        return cls(**cfg)


def self_attn_forward(self, x,
                      attn_bias_or_two_vector: Union[torch.Tensor, Tuple[torch.IntTensor, torch.IntTensor]],
                      attn_fn=None, scale_schedule=None, rope2d_freqs_grid=None, scale_ind=0):
    """
    :param (fp32) x: shaped (B or batch_size, L or seq_length, C or hidden_dim); if seq-parallel is used, the `L` dim would be shared
    :param (fp32) attn_bias_or_two_vector:
            if not using_flash:
                a block-wise, lower-triangle matrix, like:
                [[[[0, -, -, -, -, -, -, -, -, -, -, -, -, -],
                [0, 0, 0, 0, 0, -, -, -, -, -, -, -, -, -],
                [0, 0, 0, 0, 0, -, -, -, -, -, -, -, -, -],
                [0, 0, 0, 0, 0, -, -, -, -, -, -, -, -, -],
                [0, 0, 0, 0, 0, -, -, -, -, -, -, -, -, -],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]]]
                where 0 means visible and - means invisible (-inf)
            else:
                a tuple of two 1-dim int vector (VAR_visible_kvlen, VAR_invisible_qlen)
    :return: shaped (B or batch_size, L or seq_length, C or hidden_dim); if seq-parallel is used, the `L` dim would be shared
    """
    # x: fp32
    B, L, C = x.shape

    # qkv: amp, bf16
    self.mat_qkv.bias = nn.Parameter(torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)))
    qkv = self.mat_qkv(x).view(B, L, 3, self.num_heads, self.head_dim)    # 这里要修改源码改成linear的形式，便于GPTQ的融合
    self.mat_qkv.bias = None
    if self.using_flash:
        q, k, v = qkv.unbind(dim=2)
        L_dim = 1           # q or k or v: all are shaped in (B:batch_size, L:seq_len, H:heads, c:head_dim)
    else:
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        L_dim = 2   # q or k or v: all are shaped in (B:batch_size, H:heads, L:seq_len, c:head_dim)

    if self.cos_attn:   # always True
        scale_mul = self.scale_mul_1H11.clamp_max(self.max_scale_mul).exp()  # 11H1 (flash), or 1H11 (not flash)
        q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()   # fp32
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()                  # fp32
        v = v.contiguous()                                                  # bf16
    else:   # be contiguous, to make kernel happy
        q = q.contiguous()      # bf16
        k = k.contiguous()      # bf16
        v = v.contiguous()      # bf16
    if rope2d_freqs_grid is not None:
        q, k = apply_rotary_emb(q, k, scale_schedule, rope2d_freqs_grid, self.pad_to_multiplier,
                                self.rope2d_normalized_by_hw, scale_ind)  # , freqs_cis=freqs_cis)

    if self.not_update_cache:  # for training with cached kv;  no kv caching
        if self.cached_k is not None:
            k = torch.cat((self.cached_k, k), dim=L_dim)
            v = torch.cat((self.cached_v, v), dim=L_dim)
    elif self.caching:    # kv caching: only used during inference
        if self.cached_k is None:
            self.cached_k = k
            self.cached_v = v
        else:
            k = self.cached_k = torch.cat((self.cached_k, k), dim=L_dim)
            v = self.cached_v = torch.cat((self.cached_v, v), dim=L_dim)

    if self.using_flash:
        if attn_bias_or_two_vector is not None:  # training
            kw = dict(VAR_visible_kvlen=attn_bias_or_two_vector[0], VAR_invisible_qlen=attn_bias_or_two_vector[1])
        else:                                   # inference (autoregressive sampling)
            kw = dict()
        oup = flash_attn_func(q.to(v.dtype), k.to(v.dtype), v, dropout_p=0,
                              softmax_scale=self.scale, **kw).view(B, L, C)
    else:
        # if self.cos_attn: q, k are in fp32; v is in bf16
        # else: q, k, v are in bf16
        if self.use_flex_attn and attn_fn is not None:
            oup = attn_fn(q, k, v, scale=self.scale).transpose(1, 2).reshape(B, L, C)
        else:
            oup = slow_attn(query=q, key=k, value=v, scale=self.scale,
                            attn_mask=attn_bias_or_two_vector, dropout_p=0).transpose(1, 2).reshape(B, L, C)
        # oup: bf16

    return self.proj_drop(self.proj(oup))


def cross_attn_forward(self, q, ca_kv):  # 修改了mat_kv的输入
    """
    :param q: shaped as (batch, seq_len, Q_dim)
    :param ca_kv: contains several vectors, each of which is shaped as (len_i, KV_dim). We have [len_1xKV_dim, len_2xKV_dim, len_3xKV_dim, ...] and lens == [len_1, len_2, len_3, ...]
        - kv_compact: shaped as (sum(lens), KV_dim)
        - cu_seqlens_k: cumulated sum of lens
        - max_seqlen_k: int, max(lens)
    NOTE: seq_len (num of Qs) can reach 10k;  but len_i (num of KVs) must <= 256

    :return: shaped as (batch, seq_len, Q_dim)
    """
    kv_compact, cu_seqlens_k, max_seqlen_k = ca_kv
    N = kv_compact.shape[0]

    # kv_compact = F.linear(kv_compact, weight=self.mat_kv.weight, bias=torch.cat(
    #     (self.zero_k_bias, self.v_bias))).view(N, 2, self.num_heads, self.head_dim)  # NC => N2Hc
    self.mat_kv.bias = nn.Parameter(torch.cat((self.zero_k_bias, self.v_bias)))
    kv_compact = self.mat_kv(kv_compact, q.shape[1]).view(N, 2, self.num_heads, self.head_dim)  # NC => N2Hc
    self.mat_kv.bias = None
    # attn_bias = xformers.ops.fmha.BlockDiagonalMask.from_seqlens

    if not self.for_attn_pool:
        B, Lq = q.shape[:2]
        q_compact = self.mat_q(q).view(-1, self.num_heads, self.head_dim)
    else:
        B = cu_seqlens_k.shape[0] - 1
        Lq = 1
        q_compact = self.mat_q.repeat(B, 1, 1).to(dtype=kv_compact.dtype)

    if self.cos_attn:   # always False
        scale_mul = self.scale_mul_1H1.clamp_max(self.max_scale_mul).exp()
        k, v = kv_compact.unbind(dim=1)
        q_compact = F.normalize(q_compact, dim=-1).mul(scale_mul)
        k = F.normalize(k, dim=-1)
        kv_compact = torch.stack((k, v), dim=1)

    q_compact = q_compact.contiguous()
    kv_compact = kv_compact.contiguous()

    cu_seqlens_q = torch.arange(0, Lq * (B + 1), Lq, dtype=torch.int32, device=q_compact.device)
    if q_compact.dtype == torch.float32:    # todo: fp16 or bf16?
        oup = flash_attn_varlen_kvpacked_func(q=q_compact.to(dtype=torch.bfloat16), kv=kv_compact.to(dtype=torch.bfloat16), cu_seqlens_q=cu_seqlens_q,
                                              cu_seqlens_k=cu_seqlens_k, max_seqlen_q=Lq, max_seqlen_k=max_seqlen_k, dropout_p=0, softmax_scale=self.scale).reshape(B, Lq, -1)
        oup = oup.float()
    else:
        oup = flash_attn_varlen_kvpacked_func(q=q_compact, kv=kv_compact, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                                              max_seqlen_q=Lq, max_seqlen_k=max_seqlen_k, dropout_p=0, softmax_scale=self.scale).reshape(B, Lq, -1)

    return self.proj_drop(self.proj(oup))


def instead_cross_attn_forward_4ft(model, **kwargs):  # 因为ca中kv的输入与尺度无关，因此不需要修改
    from infinity.models.basic import CrossAttention
    for name, module in model.named_modules():
        if isinstance(module, CrossAttention):
            module.forward = MethodType(cross_attn_forward, module)
    return model


def instead_sa_forward_4ft(model, **kwargs):
    from infinity.models.basic import SelfAttention
    for name, module in model.named_modules():
        if isinstance(module, SelfAttention):
            module.forward = MethodType(self_attn_forward, module)  # 修改forward方法，以支持 not_update_cache
            module.not_update_cache = False  # 添加 not_update_cache，默认False
    return model


def revert_sa_forward_4ft(model, **kwargs):
    from infinity.models.basic import SelfAttention
    for name, module in model.named_modules():
        if isinstance(module, SelfAttention):
            # 删除实例属性 forward，恢复使用类的 forward 方法
            if "forward" in module.__dict__:
                del module.forward
            if hasattr(module, "not_update_cache"):
                del module.not_update_cache
    return model


def instead_attn_forward_4gptq(model, **kwargs):  # 源码修改了，所以这里不需要
    from infinity.models.basic import SelfAttention, CrossAttention
    for name, module in model.named_modules():
        if isinstance(module, SelfAttention):
            module.forward = MethodType(self_attn_forward, module)
        elif isinstance(module, CrossAttention):
            module.forward = MethodType(cross_attn_forward, module)

    return model


def revert_attn_forward_4gptq(model, **kwargs):  # 源码修改了，所以这里不需要
    from infinity.models.basic import SelfAttention, CrossAttention
    for name, module in model.named_modules():
        if isinstance(module, (SelfAttention, CrossAttention)):
            # 删除实例属性 forward，恢复使用类的 forward 方法
            if "forward" in module.__dict__:
                del module.forward

    return model
