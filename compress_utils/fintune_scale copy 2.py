import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn.functional as F
import tqdm

from infinity.models.infinity import Infinity, sample_with_top_k_top_p_also_inplace_modifying_logits_
from infinity.models.pipeline import InfinityPipeline
from infinity.models.bsq_vae.vae import vae_model
from infinity.models.basic import *
from compress_utils import quant_utils, utils
from tools.run_infinity import *

sequential = ['sa.mat_qkv', 'sa.proj', 'ca.mat_q',
              'ca.proj', 'ffn.fc1', 'ffn.fc2',]
skip_layers = ['text_proj_for_sos', 'text_proj_for_ca',
               'lvl_embed', 'head', 'word_embed'
               'ca.mat_kv',]  # ca.mat_kv 每个尺度每层的输入是一样的，不需要微调


def fintune_scale(
        infinity: Infinity,
        vae: vae_model,
        text_tokenizer: AutoTokenizer,
        text_encoder: T5EncoderModel,
        q_config: utils.Quant_Config,
        torch_dtype: torch.dtype = torch.float32,
        device: str = "cuda",
        text_promts=None,
        negative_prompt: str = "",
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
        cfg_scale: float = 3.0,
        tau: float = 0.5,
        top_k: int = 900,
        top_p: float = 0.97,
        h_div_w: float = 1.0,
        pn: str = "1M",
):
    batch_size = q_config.fintune_batch_size
    pipe_infinity = InfinityPipeline(
        infinity=infinity,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=text_tokenizer,
        torch_dtype=torch_dtype,
        device=device,
    )
    # Get scale schedule based on resolution
    scale_schedule = dynamic_resolution_h_w[h_div_w][pn]["scales"]
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    if infinity.infinity.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = scale_schedule

    # Encode prompts including negative prompt
    text_cond_tuple = pipe_infinity.encode_prompts(text_promts)

    cfg_list = [cfg_scale] * len(scale_schedule)
    tau_list = [tau] * len(scale_schedule)
    # 注册微调scale所需的线性层
    learnable_params = init_linear_4ft(infinity, q_config)
    optimizer = torch.optim.AdamW(learnable_params, lr=q_config.fintune_lr)
    # Generate images
    with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        if seed is None:
            rng = None
        else:
            rng = torch.Generator(device=device).manual_seed(seed)

        # Prepare text conditioning
        for epoch in range(q_config.fintune_epochs):
            kv_compact, lens, cu_seqlens_k, max_seqlen_k = text_cond_tuple
            # Handle CFG (Classifier Free Guidance)
            if cfg_scale != 1:
                bs = 2 * batch_size
                kv_compact_un = kv_compact.clone()
                total = 0
                for le in lens:
                    kv_compact_un[total:total + le] = infinity.infinity.cfg_uncond[:le]
                    total += le
                kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
                cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]), dim=0)
            else:
                bs = batch_size

            # Process text embeddings
            kv_compact = infinity.infinity.text_norm(kv_compact)
            sos = cond_BD = infinity.infinity.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
            kv_compact = infinity.infinity.text_proj_for_ca(kv_compact)
            ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
            last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + infinity.infinity.pos_start.expand(bs, 1, -1)

            # Initialize adaptive layer norm
            cond_BD_or_gss = infinity.infinity.shared_ada_lin(cond_BD.float()).float().contiguous()

            # Initialize tracking variables
            summed_codes = 0

            # Enable KV caching for inference
            for b in infinity.infinity.unregistered_blocks:
                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)

            # Process each scale in schedule
            num_stages_minus_1 = len(scale_schedule) - 1
            cur_L = 0

            for si, pn in enumerate(scale_schedule):
                if si >= 1000:  # trunk_scale
                    break

                cur_L += np.array(pn).prod()

                # Get attention function if using flex attention
                attn_fn = None
                if infinity.infinity.use_flex_attn:
                    attn_fn = infinity.infinity.attn_fn_compile_dict.get(tuple(scale_schedule[:(si + 1)]), None)

                # Process through transformer blocks
                layer_idx = 0
                for block_idx, b in enumerate(infinity.infinity.block_chunks):
                    if infinity.infinity.add_lvl_embeding_only_first_block and block_idx == 0:
                        last_stage = infinity.infinity.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                    if not infinity.infinity.add_lvl_embeding_only_first_block:
                        last_stage = infinity.infinity.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)

                    for m in b.module:
                        last_stage = m(
                            x=last_stage,
                            cond_BD=cond_BD_or_gss,
                            ca_kv=ca_kv,
                            attn_bias_or_two_vector=None,
                            attn_fn=attn_fn,
                            scale_schedule=scale_schedule,
                            rope2d_freqs_grid=infinity.infinity.rope2d_freqs_grid,
                            scale_ind=si
                        )
                        if (cfg_scale != 1) and (layer_idx == 0):  # cfg_insertion_layer=0
                            last_stage = cfg_scale * last_stage[:batch_size] + \
                                (1 - cfg_scale) * last_stage[batch_size:]
                            last_stage = torch.cat((last_stage, last_stage), 0)
                        layer_idx += 1

                # Get logits and sample
                logits_BlV = infinity.infinity.get_logits(
                    last_stage[:batch_size], cond_BD[:batch_size]).mul(1 / tau_list[si])

                # Handle bit label sampling
                tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
                logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
                idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                    logits_BlV,
                    rng=rng,
                    top_k=top_k,
                    top_p=top_p,
                    num_samples=1
                )[:, :, 0]
                idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)

                # Process VAE codes
                idx_Bld = idx_Bld.reshape(batch_size, pn[1], pn[2], -1)
                if infinity.infinity.apply_spatial_patchify:
                    idx_Bld = idx_Bld.permute(0, 3, 1, 2)
                    idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2)
                    idx_Bld = idx_Bld.permute(0, 2, 3, 1)
                idx_Bld = idx_Bld.unsqueeze(1)

                codes = infinity.vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type='bit_label')

                if si != num_stages_minus_1:
                    summed_codes += F.interpolate(codes,
                                                  size=vae_scale_schedule[-1], mode=infinity.vae.quantizer.z_interplote_up)
                    last_stage = F.interpolate(
                        summed_codes, size=vae_scale_schedule[si + 1], mode=infinity.vae.quantizer.z_interplote_up)
                    last_stage = last_stage.squeeze(-3)
                    if infinity.infinity.apply_spatial_patchify:
                        last_stage = torch.nn.functional.pixel_unshuffle(last_stage, 2)
                    last_stage = last_stage.reshape(*last_stage.shape[:2], -1)
                    last_stage = torch.permute(last_stage, [0, 2, 1])
                else:
                    summed_codes += codes

                if si != num_stages_minus_1:
                    last_stage = infinity.infinity.word_embed(infinity.infinity.norm0_ve(last_stage))
                    last_stage = last_stage.repeat(bs // batch_size, 1, 1)

            # Disable KV caching, 清除缓存
            for b in infinity.infinity.unregistered_blocks:
                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)


def init_linear_4ft(model: Infinity, q_config: utils.Quant_Config):
    # utils.instead_cross_attn_forward_4ft(model)  # ca.mat_kv 每个尺度每层的输入是一样的，不需要微调
    linears = quant_utils.find_qlayers(model, layers=[torch.nn.Linear])
    learnable_params = []
    for name in tqdm.tqdm(linears.keys(), desc="initializing Linear layers for fintune"):
        if any(s in name for s in sequential) and not any(s in name for s in skip_layers):
            linear = linears[name]
            layer_weight_bits = q_config.w_bits
            layer_weight_sym = not (q_config.w_asym)
            if q_config.w_bits_down_proj is not None and 'ffn.fc2' in name:
                layer_weight_bits = q_config.w_bits_down_proj
            w_quantizer = quant_utils.WeightQuantizer()
            w_quantizer.configure(
                layer_weight_bits, perchannel=True, sym=layer_weight_sym, mse=q_config.w_clip,
                groupsize=q_config.w_groupsize)
            w_quantizer.find_params_by_group(linear.weight.data)

            # 将权重替换为量化后的整数值（保持原始 dtype）
            linear.weight.data = w_quantizer.quant_only(linear.weight.data)
            parent_name, _, child_name = name.rpartition('.')
            parent = model.get_submodule(parent_name)
            ms_linear = quant_utils.MuitlScaleLinear(
                linear, q_config.fintune_scales,
                q_config.w_groupsize, layer_weight_sym, int_w=True)
            setattr(parent, child_name, ms_linear)

            # 保存原始scale和zero以供初始化
            if not hasattr(ms_linear, f'init_weight_scale'):
                ms_linear.register_parameter('init_weight_scale', nn.Parameter(w_quantizer.scale.clone()))
                if q_config.w_asym:
                    ms_linear.register_parameter('init_weight_zero', nn.Parameter(w_quantizer.zero.clone()))
                else:
                    ms_linear.register_parameter('init_weight_zero', None)

            learnable_params += ms_linear.init_weight_lnable_params()  # 初始化所有scale和zero参数
    return learnable_params


class FintuneDataLoader:
    """ 微调数据加载器，支持按模块名加载数据 """

    def __init__(infinity, path: str, px_scale: int):
        infinity.path = path
        infinity.px_scale = px_scale

        # 构造文件名，例如 scale_1_act.pt
        file_name = f"scale_{px_scale}_act.pt"
        file_path = os.path.join(path, file_name)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"未找到校准数据文件: {file_path}")

        print(f"正在从 {file_path} 加载校准数据到 CPU...")
        # 加载数据到 CPU，设置 weights_only=False 以支持加载包含 numpy 或自定义结构的数据
        infinity.data = torch.load(file_path, map_location='cpu', weights_only=False)
        infinity.inputs = torch.cat(infinity.data['input'], dim=0) if isinstance(
            infinity.data['input'], list) else infinity.data['input']
        infinity.cond_BD = infinity.data.get('cond_BD', None)
        infinity.ca_kv = infinity.data.get('ca_kv', None)
        infinity.outputs = torch.cat(infinity.data['output'], dim=0) if isinstance(
            infinity.data['output'], list) else infinity.data['output']
        assert infinity.inputs.shape[0] == infinity.outputs.shape[0], "输入输出样本数不匹配"

    def __len__(infinity):
        return len(infinity.inputs)

    def __getitem__(infinity, idx):
        return infinity.inputs[idx], infinity.outputs[idx]

    def get_all_data(infinity):
        return infinity.data

    def get_cond_BD(infinity):
        return infinity.cond_BD

    def get_ca_kv(infinity):
        return infinity.ca_kv
