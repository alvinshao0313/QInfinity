import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# 如果是debug模式，则指定GPU
if os.getenv("DEBUG_MODE") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "6"

import argparse
import json
import shutil

import cv2
import torch
torch._dynamo.config.cache_size_limit = 64
from infinity.models.basic import *
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from compress_utils import quant_utils, gptq_utils, utils, fintune_scale
from tools.run_infinity import *


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--prompt', type=str, default='a dog')
    parser.add_argument('--save_file', type=str, default='./tmp.jpg')
    parser.add_argument('--save_qmodel_path', type=str, default='',
                        help='Path to save quantized model')
    parser.add_argument('--no_mutli_scale', action='store_true', help='Do not use multi-scale for fintuning')
    parser.add_argument('--quant_config', type=str,
                        default='/home/shaoyuantian/program/QInfinity/q_config/quant_config.json',
                        help='Path to JSON quant config file')
    parser.add_argument('--save_as_dict', action='store_true', help='Save quantized model as a dictionary')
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

    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    q_config = utils.Quant_Config.from_file(args.quant_config)
    if q_config.w_bits < 16:
        if q_config.w_rtn:
            gptq_utils.rtn_fwrd(infinity, 'cuda', q_config)
        else:
            from compress_utils import cali_utils
            import random
            processor = cali_utils.MJHQDataProcessor(
                dataset_path=cali_utils.josn_path, dataset_id=q_config.cali_datasets)
            random.seed(42)
            prompts = processor.get_prompts(category=q_config.category, num_samples=q_config.cali_num_samples)

            qiantizers = gptq_utils.inf_gptq_fwrd(infinity,
                                                  vae,
                                                  text_tokenizer,
                                                  text_encoder,
                                                  prompts,
                                                  q_config=q_config,
                                                  g_seed=args.seed,
                                                  cfg_list=args.cfg,
                                                  tau_list=args.tau,
                                                  scale_schedule=scale_schedule,
                                                  cfg_insertion_layer=[args.cfg_insertion_layer],
                                                  vae_type=args.vae_type,
                                                  sampling_per_bits=args.sampling_per_bits,
                                                  enable_positive_prompt=args.enable_positive_prompt,)
        if q_config.fintune_scales is not None and len(q_config.fintune_scales) > 0:
            fintune_scale.fintune_scale(infinity, 'cuda', q_config, scale_schedule,
                                        mutli_scale=(not args.no_mutli_scale))
            args.save_as_dict = True  # 保存微调后的 scale，需要保存为 dict 格式
    if args.save_qmodel_path != '':
        s_tag = '2b' if '2b' in args.model_path else '8b'
        tag = f'W{q_config.w_bits}{"rtn" if q_config.w_rtn else "gptq"}_G{q_config.w_groupsize}{"Asy" if q_config.w_asym else "Sym"}'
        args.save_qmodel_path = os.path.join(
            args.save_qmodel_path, f'infinity_{s_tag}_{tag}_{time.strftime("%Y%m%d_%H%M%S")}')
        if os.path.exists(args.save_qmodel_path) is False:
            os.makedirs(args.save_qmodel_path)
        save_path = os.path.join(args.save_qmodel_path, f'infinity_{s_tag}_{tag}_model.pth')
        if args.save_as_dict:
            torch.save({"infinity": infinity}, save_path)
        else:
            torch.save(infinity.state_dict(), save_path)
        json_path = os.path.join(args.save_qmodel_path, 'args_log.json')
        save_dict = vars(args).copy()
        save_dict['q_config'] = vars(q_config)
        with open(json_path, 'w') as f:
            json.dump(save_dict, f, indent=4)

        print(f'Saved quantized model to {args.save_qmodel_path}')

    if q_config.a_bits < 16:
        infinity = quant_utils.model_add_accquant(infinity, q_config)
    if q_config.w_bits == 4 and q_config.a_bits == 16 and q_config.real_quant:
        from torchao.quantization import quantize_, Int4WeightOnlyConfig
        from torchao.quantization.quantize_.common import PackingFormat

        def filter_fn(mod, name):
            sequential = ['sa.mat_qkv', 'sa.proj', 'ca.mat_q', 'ca.mat_kv',
                          'ca.proj', 'ffn.fc1', 'ffn.fc2']
            skip_layers = ['text_proj_for_sos', 'text_proj_for_ca',
                           'lvl_embed', 'head', 'word_embed']

            if isinstance(mod, torch.nn.Linear):
                # Check if layer is in sequential list and NOT in skip list
                is_target = any(s in name for s in sequential) and not any(s in name for s in skip_layers)
                return is_target
            return False

        assert q_config.w_asym, "仅支持非对称量化"
        # version=1 使用 tinygemm 内核，更稳定。 version=2 使用 fastertransformer 内核，速度更快一些，但需要Hopper及以上架构支持。
        #    version=2, packing_format=PackingFormat.PLAIN 的配置对动态修改量化参数支持更好，不需要打包。
        int4_config = Int4WeightOnlyConfig(group_size=q_config.w_groupsize,
                                           version=1)
        quantize_(infinity, config=int4_config, filter_fn=filter_fn)

    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            generated_image = gen_one_img(
                infinity,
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
    args.save_file = os.path.join(
        args.save_qmodel_path, 'women.jpg') if args.save_qmodel_path != '' else args.save_file
    os.makedirs(osp.dirname(osp.abspath(args.save_file)), exist_ok=True)
    cv2.imwrite(args.save_file, generated_image.cpu().numpy())
    print(f'Save to {osp.abspath(args.save_file)}')
