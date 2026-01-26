import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


import argparse
import torch
torch._dynamo.config.cache_size_limit = 64

from infinity.models.basic import *
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
import random
import tqdm
from compress_utils import cali_utils, utils
from tools.run_infinity import *


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scale: float = None,
    dropout_p: float = 0.0,
    enable_gqa: bool = False,
    training: bool = False,
):
    if enable_gqa:
        # GQA repeats heads (dim 1), not sequence length (dim -2)
        n_rep = query.size(1) // key.size(1)
        key_states = repeat_kv(key, n_rep)
        value_states = repeat_kv(value, n_rep)
    else:
        key_states = key
        value_states = value

    if scale is None:
        scale = query.size(-1) ** -0.5

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scale
    if attention_mask is not None:
        # attention_mask shape: [B, 1, Lq, Lk]
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    if dropout_p > 0.0:
        attn_weights = nn.functional.dropout(attn_weights, p=dropout_p, training=training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    # slow_attn usually returns a Tensor only
    return attn_output, attn_weights


def sa_forward_4aw(self, x,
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

    if self.caching:    # kv caching: only used during inference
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
            # oup = slow_attn(query=q, key=k, value=v, scale=self.scale,
            #                 attn_mask=attn_bias_or_two_vector, dropout_p=0).transpose(1, 2).reshape(B, L, C)
            oup, attn_weight = eager_attention_forward(query=q, key=k, value=v,
                                                       attention_mask=attn_bias_or_two_vector, scale=self.scale, dropout_p=0.0)
            oup = oup.reshape(B, L, C)
            if L == 4096:
                self.attn_weight = getattr(self, 'attn_weight', [])
                cut_len = [scale[1]**2 for scale in scale_schedule]  # 将attn_weight按scale分割求和
                cut_len = [0] + [sum(cut_len[:i + 1]) for i in range(len(cut_len))]
                attn_weight = attn_weight.transpose(-1, -2)
                for i in range(len(cut_len) - 1):
                    if self.attn_weight.__len__() < len(cut_len) - 1:
                        # self.attn_weight.append(
                        #     attn_weight[:, :, cut_len[i]:cut_len[i + 1], :].mean(dim=-1).mean(dim=0).mean(dim=0).sum())
                        self.attn_weight.append(
                            attn_weight[:, :, cut_len[i]:cut_len[i + 1], :].mean(dim=-1).mean(dim=0).mean(dim=0).mean())
                    else:
                        # self.attn_weight[i] += attn_weight[:, :,
                        #                                    cut_len[i]:cut_len[i + 1], :].mean(dim=-1).mean(dim=0).mean(dim=0).sum()
                        self.attn_weight[i] += attn_weight[:, :,
                                                           cut_len[i]:cut_len[i + 1], :].mean(dim=-1).mean(dim=0).mean(dim=0).mean()
        # oup: bf16
    return self.proj_drop(self.proj(oup))


def instead_sa_forward_4aw(model, **kwargs):
    from infinity.models.basic import SelfAttention
    from types import MethodType
    for name, module in model.named_modules():
        if isinstance(module, SelfAttention):
            module.forward = MethodType(sa_forward_4aw, module)  # 修改forward方法，以便获取注意力权重
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--save_act_path', type=str, default='./data/attn_weights_no_sink_last_scale',
                        help='Path to save collected activations')
    parser.add_argument('--quant_config', type=str,
                        default='./q_config/quant_config.json',
                        help='Path to JSON quant config file')
    parser.add_argument('--tempure', type=float, default=1., help='Temperature for softmax on attention weights')
    args = parser.parse_args()

    """ 设置推理参数
    """
    args.pn = '1M'
    args.use_scale_schedule_embedding = 0
    args.use_bit_label = 1
    args.cfg = "4"
    args.rope2d_normalized_by_hw = 2
    args.add_lvl_embeding_only_first_block = 1
    args.rope2d_each_sa_layer = 1
    args.text_encoder_ckpt = "/home/shaoyuantian/program/pretrained_models/infinity/flan-t5-xl"
    args.text_channels = 2048

    args.seed = 1

    # --- infinity 2b ---
    args.model_type = "infinity_2b"
    args.vae_type = 32
    args.tau = 0.5
    args.checkpoint_type = 'torch'
    args.apply_spatial_patchify = 0

    args.vae_path = "/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_vae_d32reg.pth"
    args.model_path = "/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_2b_reg.pth"
    """ 以上是 infinity 2b 相关参数，debug 时使用
    """

    # parse cfg
    args.cfg = list(map(float, args.cfg.split(',')))
    if len(args.cfg) == 1:
        args.cfg = args.cfg[0]

    # load text encoder
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    # load vae
    vae = load_visual_tokenizer(args)
    # load infinity
    infinity = load_transformer(vae, args)

    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    q_config = utils.Quant_Config.from_file(args.quant_config)
    processor = cali_utils.MJHQDataProcessor(
        dataset_path=cali_utils.josn_path, dataset_id=q_config.cali_datasets)
    random.seed(42)
    prompts = processor.get_prompts(category=q_config.category, num_samples=q_config.cali_num_samples)

    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    instead_sa_forward_4aw(infinity)

    for prompt in tqdm.tqdm(prompts, desc="Generating images and collecting activations"):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                generated_image = gen_one_img(
                    infinity,
                    vae,
                    text_tokenizer,
                    text_encoder,
                    prompt,
                    g_seed=args.seed,
                    gt_leak=0,
                    gt_ls_Bl=None,
                    cfg_list=args.cfg,
                    tau_list=args.tau,
                    scale_schedule=scale_schedule,
                    cfg_insertion_layer=[args.cfg_insertion_layer],
                    vae_type=args.vae_type,
                    sampling_per_bits=args.sampling_per_bits,
                    enable_positive_prompt=args.enable_positive_prompt,
                )
    del vae, text_encoder, text_tokenizer
    # 保存激活值到指定路径
    os.makedirs(args.save_act_path, exist_ok=True)
    scale_weights = {}
    for name, module in infinity.named_modules():
        if isinstance(module, SelfAttention):
            scale_weights[name] = {}
            if hasattr(module, 'attn_weight') and module.attn_weight:
                weights = torch.stack(module.attn_weight)
                weights[0] = weights.mean()  # 可能全部mean不合适，前几个尺度mean会好一点
                tmp = torch.softmax(weights / math.sqrt(args.tempure), dim=0, dtype=torch.float32)
                # tmp = torch.stack(module.attn_weight).float()  # sum
                # tmp = tmp / tmp.sum()
            scale_weights[name] = {scale_schedule[i]: tmp[i] for i in range(len(scale_schedule))}
    act_data = {'scale_weights': scale_weights,
                'scale_schedule': scale_schedule}
    torch.save(act_data, os.path.join(args.save_act_path, f'attn_weights_sa_4aw_mean_{args.tempure:.2f}.pth'))
    print(f"Saved attention weights to {args.save_act_path}")
