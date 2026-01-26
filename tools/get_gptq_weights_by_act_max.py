import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ["CUDA_VISIBLE_DEVICES"] = "7"


import argparse
import torch
torch._dynamo.config.cache_size_limit = 64

from infinity.models.basic import *
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
import random
import tqdm
from compress_utils import cali_utils, utils
from tools.run_infinity import *
from compress_utils import quant_utils
from compress_utils.fintune_scale import sequential, skip_layers


class SaveInputOutputHook:
    def __init__(self, module, name):
        self.module = module
        self.name = name
        # 使用 with_kwargs=True 以捕获关键字参数
        self.hook = module.register_forward_hook(self.hook_fn, with_kwargs=True)

    def init_cache(self, scale_schedule):
        self.max = {scale: [] for scale in scale_schedule}

    def hook_fn(self, module, args, kwargs, output):
        if args:
            inp = args[0]
        elif 'x' in kwargs:
            inp = kwargs['x']
        else:
            raise ValueError("No input 'x' found in args or kwargs")
        token_num = int(math.sqrt(inp.shape[1]))
        scale = (1, token_num, token_num)
        self.max[scale].append(inp.detach().abs().max().item())

    def get_perm_idx(self, size, cut, device):
        g = torch.Generator(device=device)
        g.manual_seed(42)  # 保证每次运行结果一致
        perm_idx = torch.randperm(size, generator=g, device=device)[:size // cut]
        return perm_idx

    def close(self):
        self.hook.remove()
        del self.max


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--save_act_path', type=str, default='./data/act_max_weights',
                        help='Path to save collected activations')
    parser.add_argument('--quant_config', type=str,
                        default='./q_config/quant_config.json',
                        help='Path to JSON quant config file')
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

    hooks = {}
    linears = quant_utils.find_qlayers(infinity, layers=[torch.nn.Linear])

    for name, module in tqdm.tqdm(linears.items(), desc="initializing Linear layers for fintune"):
        if any(s in name for s in sequential) and not any(s in name for s in skip_layers):
            hook = SaveInputOutputHook(module, name)
            hook.init_cache(scale_schedule)
            hooks[name] = hook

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
    del infinity, vae, text_encoder, text_tokenizer
    # 保存激活值到指定路径
    os.makedirs(args.save_act_path, exist_ok=True)
    scale_weights = {}
    for hook_name, hook in hooks.items():
        scale_weights[hook_name] = {}
        for scale in scale_schedule:
            scale_weights[hook_name][scale] = max(hook.max[scale])
        norm_weights = torch.softmax(torch.tensor(list(scale_weights[hook_name].values())), dim=0)
        scale_weights[hook_name] = {scale: norm_weights[idx].item() for idx, scale in enumerate(scale_schedule)}
    act_data = {'scale_weights': scale_weights,
                'scale_schedule': scale_schedule}
    save_path = os.path.join(args.save_act_path, f"act_max_weights.pt")
    torch.save(act_data, save_path)
    print(f"Saved activations to {save_path}")

    # 移除hooks
    for hook in hooks.values():
        hook.close()
