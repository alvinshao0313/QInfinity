import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ["CUDA_VISIBLE_DEVICES"] = "4"


import argparse
import torch
torch._dynamo.config.cache_size_limit = 64

from infinity.models.basic import *
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
import random
import tqdm
from compress_utils import cali_utils, utils
from tools.run_infinity import *
import matplotlib.pyplot as plt
import seaborn as sns


class SaveInputOutputHook:
    def __init__(self, module, name, max_samples=20000):
        self.module = module
        self.name = name
        self.max_samples = max_samples
        self.samples = {}
        # 使用 with_kwargs=True 以捕获关键字参数
        self.hook = module.register_forward_hook(self.hook_fn, with_kwargs=True)

    def init_cache(self, scale_schedule):
        self.samples = {scale: [] for scale in scale_schedule}

    def hook_fn(self, module, args, kwargs, output):
        if args:
            inp = args[0]
        elif 'x' in kwargs:
            inp = kwargs['x']
        else:
            raise ValueError("No input 'x' found in args or kwargs")

        scale_schedule = kwargs.get('scale_schedule', None)
        scale_ind = kwargs.get('scale_ind', None)
        scale = scale_schedule[scale_ind]

        # 采样以减少内存占用并加快绘图速度
        flat_inp = inp[0].detach().cpu().float().reshape(-1)
        if flat_inp.numel() > self.max_samples:
            # 使用固定种子保证可复现性
            g = torch.Generator()
            g.manual_seed(42)
            perm = torch.randperm(flat_inp.numel(), generator=g)[:self.max_samples]
            sampled_val = flat_inp[perm]
        else:
            sampled_val = flat_inp

        self.samples[scale].append(sampled_val)

    def close(self):
        self.hook.remove()
        del self.samples


def plot_act_boxplot(act_data, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for hook_name, scales_dict in act_data.items():
        print(f"Plotting for {hook_name}...")

        # 排序 scales (假设 scale 是字符串形式的 tuple, 如 '(1, 64, 64)')
        # 我们按照分辨率从小到大排序，或者按照生成顺序
        sorted_scales = sorted(scales_dict.keys(), key=lambda x: eval(x)[1] * eval(x)[2])

        plot_data = []
        labels = []

        for scale in sorted_scales:
            samples = scales_dict[scale]
            if samples.size > 0:
                plot_data.append(samples)
                # 简化标签，只显示分辨率
                h, w = eval(scale)[1], eval(scale)[2]
                labels.append(f"{h}x{w}")

        if not plot_data:
            continue

        plt.figure(figsize=(6, 6))
        # fliersize=1 控制离群点大小，使其看起来像参考图
        sns.boxplot(data=plot_data, width=0.5, fliersize=1, whis=(1, 99), linewidth=1, palette="husl")

        plt.xticks(range(len(labels)), labels, rotation=45)
        plt.xlabel("Scale (Resolution)")
        plt.ylabel("Activation Range")
        plt.title(f"Activation Distribution across Scales - {hook_name}")
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        save_name = f"boxplot_{hook_name.replace('.', '_')}.png"
        save_path = os.path.join(out_dir, save_name)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved plot to {save_path}")


def get_act_samples(args):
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

    # 创建hooks,收集 cross attn block 输入输出的激活值
    hooks = {}
    # block_name = ['block_chunks.0.module.0', 'block_chunks.7.module.3']
    from infinity.models.basic import CrossAttnBlock
    for name, module in infinity.named_modules():
        if isinstance(module, CrossAttnBlock):
            hook = SaveInputOutputHook(module, name)
            hook.init_cache(scale_schedule)
            hooks[name] = hook
    for prompt in tqdm.tqdm(prompts[:5], desc="Generating images and collecting activations"):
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
    act_data = {}
    for hook_name, hook in hooks.items():
        # 将每个 scale 的多个 batch 采样合并
        processed_samples = {}
        for scale, sample_list in hook.samples.items():
            if sample_list:
                processed_samples[str(scale)] = torch.cat(sample_list).numpy()
        act_data[hook_name] = processed_samples

    # save_path = os.path.join(args.save_act_path, "act_samples_for_boxplot.pt")
    # torch.save(act_data, save_path)
    # print(f"Saved activation samples to {save_path}")

    # 移除hooks
    for hook in hooks.values():
        hook.close()

    return act_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--prompt', type=str, default='a dog')
    parser.add_argument('--save_act_path', type=str, default='./data/act_mean_std',
                        help='Path to save the collected activations')
    parser.add_argument('--quant_config', type=str, default='./q_config/quant_config.json',
                        help='Path to JSON quant config file')
    parser.add_argument('--out_dir', type=str, default='./plots/act_boxplots')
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

    act_data = get_act_samples(args)
    plot_act_boxplot(act_data, out_dir='./plots/act_boxplots')
