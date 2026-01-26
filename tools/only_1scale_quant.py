import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "7"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from typing import List
import math
import time
import hashlib
import yaml
import argparse
import json
import shutil
import re

import cv2
import numpy as np
import torch
torch._dynamo.config.cache_size_limit = 64
import pandas as pd
from transformers import AutoTokenizer, T5TokenizerFast
from transformers.models.t5.modeling_t5 import T5EncoderModel
from PIL import Image, ImageEnhance
import torch.nn.functional as F

from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_
from infinity.models.basic import *
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
import matplotlib.pyplot as plt
from compress_utils import quant_utils, gptq_utils, utils
from tools.run_infinity import *
from types import MethodType


def gen_one_img_by_2inf(
    infinity,
    qinfinity,
    q_scale_schedule,
    vae,
    text_tokenizer,
    text_encoder,
    prompt,
    cfg_list=[],
    tau_list=[],
    negative_prompt='',
    scale_schedule=None,
    top_k=900,
    top_p=0.97,
    cfg_sc=3,
    cfg_exp_k=0.0,
    cfg_insertion_layer=-5,
    vae_type=0,
    gumbel=0,
    softmax_merge_topk=-1,
    gt_leak=-1,
    gt_ls_Bl=None,
    g_seed=None,
    sampling_per_bits=1,
    enable_positive_prompt=0,
):
    sstt = time.time()
    if not isinstance(cfg_list, list):
        cfg_list = [cfg_list] * len(scale_schedule)
    if not isinstance(tau_list, list):
        tau_list = [tau_list] * len(scale_schedule)
    text_cond_tuple = encode_prompt(text_tokenizer, text_encoder, prompt, enable_positive_prompt)
    if negative_prompt:
        negative_label_B_or_BLT = encode_prompt(text_tokenizer, text_encoder, negative_prompt)
    else:  # in this way
        negative_label_B_or_BLT = None
    # 替换 infinity 的 autoregressive_infer_cfg 方法
    infinity.autoregressive_infer_cfg = MethodType(autoregressive_infer_cfg_by_2inf, infinity)
    # print(f'cfg: {cfg_list}, tau: {tau_list}')
    with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        stt = time.time()
        _, _, img_list = infinity.autoregressive_infer_cfg(
            vae=vae,
            q_infinity=qinfinity,
            q_scale_schedule=q_scale_schedule,
            scale_schedule=scale_schedule,
            label_B_or_BLT=text_cond_tuple, g_seed=g_seed,
            B=1, negative_label_B_or_BLT=negative_label_B_or_BLT, force_gt_Bhw=None,
            cfg_sc=cfg_sc, cfg_list=cfg_list, tau_list=tau_list, top_k=top_k, top_p=top_p,
            returns_vemb=1, ratio_Bl1=None, gumbel=gumbel, norm_cfg=False,
            cfg_exp_k=cfg_exp_k, cfg_insertion_layer=cfg_insertion_layer,
            vae_type=vae_type, softmax_merge_topk=softmax_merge_topk,
            ret_img=True, trunk_scale=1000,
            gt_leak=gt_leak, gt_ls_Bl=gt_ls_Bl, inference_mode=True,
            sampling_per_bits=sampling_per_bits,
        )
    # print(f"cost: {time.time() - sstt}, infinity cost={time.time() - stt}")
    img = img_list[0]
    return img


@torch.no_grad()
def merge_kv_cache_from_other_model(model, other_model):
    L_dim = 1 if model.using_flash else 2
    if model.cached_k is None:
        model.cached_k = other_model.cached_k
        model.cached_v = other_model.cached_v
    else:
        model.cached_k = torch.cat((model.cached_k, other_model.cached_k), dim=L_dim)
        model.cached_v = torch.cat((model.cached_v, other_model.cached_v), dim=L_dim)
    other_model.cached_k = None
    other_model.cached_v = None


@torch.no_grad()
def autoregressive_infer_cfg_by_2inf(
    self,
    vae=None,
    q_infinity=None,
    q_scale_schedule=None,
    scale_schedule=None,
    label_B_or_BLT=None,
    B=1, negative_label_B_or_BLT=None, force_gt_Bhw=None,
    g_seed=None, cfg_list=[], tau_list=[], cfg_sc=3, top_k=0, top_p=0.0,
    returns_vemb=0, ratio_Bl1=None, gumbel=0, norm_cfg=False,
    cfg_exp_k: float = 0.0, cfg_insertion_layer=[-5],
    vae_type=0, softmax_merge_topk=-1, ret_img=False,
    trunk_scale=1000,
    gt_leak=0, gt_ls_Bl=None,
    inference_mode=False,
    save_img_path=None,
    sampling_per_bits=1,
):   # returns List[idx_Bl]
    if g_seed is None:
        rng = None
    else:
        self.rng.manual_seed(g_seed)
        rng = self.rng
    assert len(cfg_list) >= len(scale_schedule)
    assert len(tau_list) >= len(scale_schedule)

    # scale_schedule is used by infinity, vae_scale_schedule is used by vae if there exists a spatial patchify,
    # we need to convert scale_schedule to vae_scale_schedule by multiply 2 to h and w
    if self.apply_spatial_patchify:  # not in this way
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:  # infer in this way
        vae_scale_schedule = scale_schedule

    kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
    if any(np.array(cfg_list) != 1):  # infer in this way
        bs = 2 * B
        if not negative_label_B_or_BLT:  # infer in this way
            kv_compact_un = kv_compact.clone()
            total = 0
            for le in lens:
                kv_compact_un[total:total + le] = (self.cfg_uncond)[:le]
                total += le
            kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
            cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]), dim=0)
        else:  # not in this way
            kv_compact_un, lens_un, cu_seqlens_k_un, max_seqlen_k_un = negative_label_B_or_BLT
            kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
            cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k_un[1:] + cu_seqlens_k[-1]), dim=0)
            max_seqlen_k = max(max_seqlen_k, max_seqlen_k_un)
    else:  # not in this way
        bs = B

    kv_compact = self.text_norm(kv_compact)
    sos = cond_BD = self.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))  # sos shape: [2, 4096]
    kv_compact = self.text_proj_for_ca(kv_compact)  # kv_compact shape: [304, 4096]
    ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
    last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + self.pos_start.expand(bs, 1, -1)

    with torch.amp.autocast('cuda', enabled=False):
        cond_BD_or_gss = self.shared_ada_lin(cond_BD.float()).float().contiguous()
    accu_BChw, cur_L, ret = None, 0, []  # current length, list of reconstructed images
    idx_Bl_list, idx_Bld_list = [], []

    if inference_mode:  # 推理时开启 self attn 的 kv_caching
        for b in self.unregistered_blocks:
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)
        for b in q_infinity.unregistered_blocks:    # 开启量化模型的 self attn kv_caching
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)
    else:  # not in this way
        assert self.num_block_chunks > 1
        for block_chunk_ in self.block_chunks:
            for module in block_chunk_.module.module:
                (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(True)

    abs_cfg_insertion_layers = []
    add_cfg_on_logits, add_cfg_on_probs = False, False
    leng = len(self.unregistered_blocks)
    for item in cfg_insertion_layer:
        if item == 0:  # add cfg on logits # infer in this way
            add_cfg_on_logits = True
        elif item == 1:  # add cfg on probs # not in this way
            add_cfg_on_probs = True  # todo in the future, we may want to add cfg on logits and probs
        elif item < 0:  # determine to add cfg at item-th layer's output # not in this way
            assert leng + \
                item > 0, f'cfg_insertion_layer: {item} is not valid since len(unregistered_blocks)={self.num_block_chunks}'
            abs_cfg_insertion_layers.append(leng + item)
        else:  # not in this way
            raise ValueError(f'cfg_insertion_layer: {item} is not valid')

    num_stages_minus_1 = len(scale_schedule) - 1
    summed_codes = 0
    for si, pn in enumerate(scale_schedule):   # si: i-th segment
        cfg = cfg_list[si]
        if si >= trunk_scale:
            break
        cur_L += np.array(pn).prod()

        need_to_pad = 0
        attn_fn = None
        if self.use_flex_attn:  # not in this way
            # need_to_pad = (self.pad_to_multiplier - cur_L % self.pad_to_multiplier) % self.pad_to_multiplier
            # if need_to_pad:
            #     last_stage = F.pad(last_stage, (0, 0, 0, need_to_pad))
            attn_fn = self.attn_fn_compile_dict.get(tuple(scale_schedule[:(si + 1)]), None)

        # assert self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].sum() == 0, f'AR with {(self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L] != 0).sum()} / {self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].numel()} mask item'
        layer_idx = 0

        block_chunks = q_infinity.block_chunks if pn == q_scale_schedule else self.block_chunks
        for block_idx, b in enumerate(block_chunks):
            # last_stage shape: [4, 1, 2048], cond_BD_or_gss.shape: [4, 1, 6, 2048], ca_kv[0].shape: [64, 2048], ca_kv[1].shape [5], ca_kv[2]: int
            if self.add_lvl_embeding_only_first_block and block_idx == 0:  # infer in this way, only at first block
                last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule,
                                                   need_to_pad=need_to_pad)
            if not self.add_lvl_embeding_only_first_block:  # not in this way
                last_stage = self.add_lvl_embeding(last_stage, si, scale_schedule,
                                                   need_to_pad=need_to_pad)

            for m in b.module:
                last_stage = m(x=last_stage, cond_BD=cond_BD_or_gss, ca_kv=ca_kv, attn_bias_or_two_vector=None,
                               attn_fn=attn_fn, scale_schedule=scale_schedule, rope2d_freqs_grid=self.rope2d_freqs_grid, scale_ind=si)
                if (cfg != 1) and (layer_idx in abs_cfg_insertion_layers):  # not in this way
                    # print(f'add cfg={cfg} on {layer_idx}-th layer output')
                    last_stage = cfg * last_stage[:B] + (1 - cfg) * last_stage[B:]
                    last_stage = torch.cat((last_stage, last_stage), 0)
                layer_idx += 1

        if pn == q_scale_schedule:  # 将q_infinity 生成的cache添加到 infinity 中
            for b_inf, b_qinf in zip(self.unregistered_blocks, q_infinity.unregistered_blocks):
                merge_kv_cache_from_other_model((b_inf.sa if isinstance(b_inf, CrossAttnBlock) else b_inf.attn),
                                                b_qinf.sa if isinstance(b_qinf, CrossAttnBlock) else b_qinf.attn)

        if (cfg != 1) and add_cfg_on_logits:  # infer in this way 计算视觉VQ特征编码的logits时加入cfg
            # print(f'add cfg on add_cfg_on_logits')
            logits_BlV = self.get_logits(last_stage, cond_BD).mul(1 / tau_list[si])
            logits_BlV = cfg * logits_BlV[:B] + (1 - cfg) * logits_BlV[B:]
        else:  # not in this way
            logits_BlV = self.get_logits(last_stage[:B], cond_BD[:B]).mul(1 / tau_list[si])

        if self.use_bit_label:  # infer in this way 将logits reshape成每2位一组进行采样 对于2b 模型是32个类别 做0/1采样
            tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
            logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
            idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits_BlV, rng=rng, top_k=top_k or self.top_k, top_p=top_p or self.top_p, num_samples=1)[:, :, 0]
            idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)
        else:  # not in this way
            idx_Bl = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits_BlV, rng=rng, top_k=top_k or self.top_k, top_p=top_p or self.top_p, num_samples=1)[:, :, 0]
        if vae_type != 0:  # infer in this way
            assert returns_vemb
            if si < gt_leak:  # not in this way
                idx_Bld = gt_ls_Bl[si]
            else:  # infer in this way
                assert pn[0] == 1
                idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1)  # shape: [B, h, w, d] or [B, h, w, 4d]
                if self.apply_spatial_patchify:  # unpatchify operation # not in this way
                    idx_Bld = idx_Bld.permute(0, 3, 1, 2)  # [B, 4d, h, w]
                    idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2)  # [B, d, 2h, 2w]
                    idx_Bld = idx_Bld.permute(0, 2, 3, 1)  # [B, 2h, 2w, d]
                idx_Bld = idx_Bld.unsqueeze(1)  # [B, 1, h, w, d] or [B, 1, 2h, 2w, d]

            idx_Bld_list.append(idx_Bld)
            codes = vae.quantizer.lfq.indices_to_codes(  # 依据采样结果映射到连续的codebook向量上
                idx_Bld, label_type='bit_label')  # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]
            if si != num_stages_minus_1:  # infer in this way
                summed_codes += F.interpolate(codes,  # 上采样到64x64大小，作为尺度残差
                                              size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up)
                # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]
                last_stage = F.interpolate(  # 下采样的下一尺度序列，作为下一尺度的输入的初始值
                    summed_codes, size=vae_scale_schedule[si + 1], mode=vae.quantizer.z_interplote_up)
                last_stage = last_stage.squeeze(-3)  # [B, d, h, w] or [B, d, 2h, 2w]
                if self.apply_spatial_patchify:  # patchify operation # not in this way
                    last_stage = torch.nn.functional.pixel_unshuffle(last_stage, 2)  # [B, 4d, h, w]
                last_stage = last_stage.reshape(*last_stage.shape[:2], -1)  # [B, d, h*w] or [B, 4d, h*w]
                last_stage = torch.permute(last_stage, [0, 2, 1])  # [B, h*w, d] or [B, h*w, 4d]
            else:  # also infer in this way
                summed_codes += codes
        else:  # not in this way
            if si < gt_leak:
                idx_Bl = gt_ls_Bl[si]
            h_BChw = self.quant_only_used_in_inference[0].embedding(idx_Bl).float()   # BlC

            # h_BChw = h_BChw.float().transpose_(1, 2).reshape(B, self.d_vae, scale_schedule[si][0], scale_schedule[si][1])
            h_BChw = h_BChw.transpose_(1, 2).reshape(
                B, self.d_vae, scale_schedule[si][0], scale_schedule[si][1], scale_schedule[si][2])
            ret.append(h_BChw if returns_vemb != 0 else idx_Bl)
            idx_Bl_list.append(idx_Bl)
            if si != num_stages_minus_1:
                accu_BChw, last_stage = self.quant_only_used_in_inference[0].one_step_fuse(
                    si, num_stages_minus_1 + 1, accu_BChw, h_BChw, scale_schedule)

        if si != num_stages_minus_1:  # in this way
            last_stage = self.word_embed(self.norm0_ve(last_stage))  # 将下一尺度的输入初始值embedding后作为下一尺度的输入
            last_stage = last_stage.repeat(bs // B, 1, 1)

    if inference_mode:  # in this way
        for b in self.unregistered_blocks:
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)
    else:  # not in this way
        assert self.num_block_chunks > 1
        for block_chunk_ in self.block_chunks:
            for module in block_chunk_.module.module:
                (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(False)

    if not ret_img:  # not in this way
        return ret, idx_Bl_list, []

    if vae_type != 0:  # in this way
        img = vae.decode(summed_codes.squeeze(-3))
    else:  # not in this way
        img = vae.viz_from_ms_h_BChw(ret, scale_schedule=scale_schedule, same_shape=True, last_one=True)

    img = (img + 1) / 2
    img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))
    return ret, idx_Bl_list, img


def load_q_transformer(vae, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = args.q_model_path
    if args.checkpoint_type == 'torch':
        # copy large model to local; save slim to local; and copy slim to nas; load local slim model
        if osp.exists(args.cache_dir):
            local_model_path = osp.join(args.cache_dir, 'tmp', model_path.replace('/', '_'))
        else:
            local_model_path = model_path
        if args.enable_model_cache:
            slim_model_path = model_path.replace('ar-', 'slim-')
            local_slim_model_path = local_model_path.replace('ar-', 'slim-')
            os.makedirs(osp.dirname(local_slim_model_path), exist_ok=True)
            print(f'model_path: {model_path}, slim_model_path: {slim_model_path}')
            print(f'local_model_path: {local_model_path}, local_slim_model_path: {local_slim_model_path}')
            if not osp.exists(local_slim_model_path):
                if osp.exists(slim_model_path):
                    print(f'copy {slim_model_path} to {local_slim_model_path}')
                    shutil.copyfile(slim_model_path, local_slim_model_path)
                else:
                    if not osp.exists(local_model_path):
                        print(f'copy {model_path} to {local_model_path}')
                        shutil.copyfile(model_path, local_model_path)
                    save_slim_model(local_model_path, save_file=local_slim_model_path, device=device)
                    print(f'copy {local_slim_model_path} to {slim_model_path}')
                    if not osp.exists(slim_model_path):
                        shutil.copyfile(local_slim_model_path, slim_model_path)
                        os.remove(local_model_path)
                        os.remove(model_path)
            slim_model_path = local_slim_model_path
        else:
            slim_model_path = model_path
        print(f'load checkpoint from {slim_model_path}')
    elif args.checkpoint_type == 'torch_shard':
        slim_model_path = model_path

    if args.model_type == 'infinity_2b':
        kwargs_model = dict(depth=32, embed_dim=2048, num_heads=2048 // 128,
                            drop_path_rate=0.1, mlp_ratio=4, block_chunks=8)  # 2b model
    elif args.model_type == 'infinity_8b':
        kwargs_model = dict(depth=40, embed_dim=3584, num_heads=28, drop_path_rate=0.1, mlp_ratio=4, block_chunks=8)
    elif args.model_type == 'infinity_layer12':
        kwargs_model = dict(depth=12, embed_dim=768, num_heads=8, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4)
    elif args.model_type == 'infinity_layer16':
        kwargs_model = dict(depth=16, embed_dim=1152, num_heads=12, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4)
    elif args.model_type == 'infinity_layer24':
        kwargs_model = dict(depth=24, embed_dim=1536, num_heads=16, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4)
    elif args.model_type == 'infinity_layer32':
        kwargs_model = dict(depth=32, embed_dim=2080, num_heads=20, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4)
    elif args.model_type == 'infinity_layer40':
        kwargs_model = dict(depth=40, embed_dim=2688, num_heads=24, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4)
    elif args.model_type == 'infinity_layer48':
        kwargs_model = dict(depth=48, embed_dim=3360, num_heads=28, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4)
    infinity = load_infinity(
        rope2d_each_sa_layer=args.rope2d_each_sa_layer,
        rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
        use_scale_schedule_embedding=args.use_scale_schedule_embedding,
        pn=args.pn,
        use_bit_label=args.use_bit_label,
        add_lvl_embeding_only_first_block=args.add_lvl_embeding_only_first_block,
        model_path=slim_model_path,
        scale_schedule=None,
        vae=vae,
        device=device,
        model_kwargs=kwargs_model,
        text_channels=args.text_channels,
        apply_spatial_patchify=args.apply_spatial_patchify,
        use_flex_attn=args.use_flex_attn,
        bf16=args.bf16,
        checkpoint_type=args.checkpoint_type,
    )
    return infinity


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--prompt', type=str, default='a dog')
    parser.add_argument('--save_file', type=str, default='./q1_tmp.jpg')
    parser.add_argument('--q_model_path', type=str,
                        default='./int4_scale_test/infinity_2b_W4gptq_G128Asy_1scale/infinity_2b_W4gptq_G128Asy_model.pth',
                        help='Path to quantized infinity model checkpoint')
    parser.add_argument('--q_scale', type=int, default=1,
                        help='Quantization scale to use')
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

    args.prompt = "a beautifual Chinese woman in her late 30s, wearing a suit and tie, looking at the camera"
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
    q_infinity = load_q_transformer(vae, args)

    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]
    q_scale_schedule = next((s for s in scale_schedule if s[1] == args.q_scale), None)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            generated_image = gen_one_img_by_2inf(
                infinity,
                q_infinity,
                q_scale_schedule,
                vae,
                text_tokenizer,
                text_encoder,
                args.prompt,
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
    os.makedirs(osp.dirname(osp.abspath(args.save_file)), exist_ok=True)
    cv2.imwrite(args.save_file, generated_image.cpu().numpy())
    print(f'Save to {osp.abspath(args.save_file)}')
