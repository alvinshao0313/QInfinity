import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
import sys
import random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn.functional as F
import tqdm
from torch.utils.checkpoint import checkpoint
from infinity.models.infinity import Infinity
from infinity.models.basic import *
from compress_utils import quant_utils, utils
from tools.run_infinity import *

sequential = ['sa.mat_qkv', 'sa.proj', 'ca.mat_q',
              'ca.proj', 'ffn.fc1', 'ffn.fc2',]
skip_layers = ['text_proj_for_sos', 'text_proj_for_ca',
               'lvl_embed', 'head', 'word_embed'
               'ca.mat_kv',]  # ca.mat_kv 每个尺度每层的输入是一样的，不需要微调


def rebuild_ca_kv(ca_kv_data, device='cpu'):
    """
    将数据重构成 Flash Attention 所需的格式 (3个元素)。支持单样本或 Batch 列表。
    """
    if ca_kv_data is None:
        return None

    # 如果是 list，说明是 DataLoader 传来的一个 batch 的数据
    if isinstance(ca_kv_data, list):
        all_kv_compact = []
        all_lens = []
        for item in ca_kv_data:
            # item 是 (kv_compact, cu_seqlens_k, max_seqlen_k)
            kv_compact, cu_seqlens_k, _ = item
            all_kv_compact.append(kv_compact)
            # 从 cu_seqlens_k 还原出每个样本的真实长度 lens
            # cu_seqlens_k 是 [0, len1, len1+len2, ...]
            lens = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).tolist()
            all_lens.extend(lens)

        res_kv_compact = torch.cat(all_kv_compact, dim=0).to(device)
        res_cu_seqlens_k = torch.zeros(len(all_lens) + 1, dtype=torch.int32, device=device)
        res_cu_seqlens_k[1:] = torch.tensor(all_lens, dtype=torch.int32, device=device).cumsum(0)
        res_max_seqlen_k = max(all_lens)
        return (res_kv_compact, res_cu_seqlens_k, res_max_seqlen_k)

    # 如果是单个 tuple (kv_compact, cu_seqlens_k, max_seqlen_k)
    if isinstance(ca_kv_data, (tuple, list)) and len(ca_kv_data) == 3:
        return (
            ca_kv_data[0].to(device) if isinstance(ca_kv_data[0], torch.Tensor) else ca_kv_data[0],
            ca_kv_data[1].to(device) if isinstance(ca_kv_data[1], torch.Tensor) else ca_kv_data[1],
            ca_kv_data[2]
        )

    return ca_kv_data


def fintune_collate_fn(batch):
    """
    自定义 collate_fn，处理变长文本特征。
    """
    input_dicts = [item[0] for item in batch]
    output_dicts = [item[1] for item in batch]

    # 1. 合并 h_dict (图像激活值长度固定，可以直接 stack)
    h_keys = input_dicts[0]['h_dict'].keys()
    collated_h_dict = {
        key: torch.stack([d['h_dict'][key] for d in input_dicts]).flatten(0, 1)
        for key in h_keys
    }

    # 2. 合并 cond_BD
    collated_cond_BD = torch.stack([d['cond_BD'] for d in input_dicts]).flatten(0, 1)

    # 3. 合并 ca_kv (保持为 list，交给 rebuild_ca_kv 处理)
    collated_ca_kv = [d['ca_kv'] for d in input_dicts]

    # 4. 合并 targets
    target_keys = output_dicts[0].keys()
    collated_targets = {
        key: torch.stack([d[key] for d in output_dicts]).flatten(0, 1)
        for key in target_keys
    }

    res_input_dict = {
        "h_dict": collated_h_dict,
        "cond_BD": collated_cond_BD,
        "ca_kv": collated_ca_kv
    }

    return res_input_dict, collated_targets


def set_seed(seed: int):
    # 1. Python
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. PyTorch CPU
    torch.manual_seed(seed)

    # 4. PyTorch CUDA
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fintune_scale(model: Infinity, device: str, q_config: utils.Quant_Config,
                  full_scale_schedule: list, mutli_scale: bool = True
                  ):
    """ 微调量化后模型的scale参数以提升性能 """
    model.to(device)
    model.eval()

    num_epochs = q_config.fintune_epochs
    batch_size = q_config.fintune_batch_size
    set_seed(q_config.fintune_seed)

    # 加载微调数据
    data_loader = FintuneDataLoader(path=q_config.fintune_data_path)
    loader = torch.utils.data.DataLoader(
        data_loader, batch_size=batch_size, shuffle=False, collate_fn=fintune_collate_fn)

    lnable_params = init_linear_4ft(model, q_config, mutli_scale=mutli_scale)
    utils.instead_sa_forward_4ft(model)
    optimizer = torch.optim.AdamW(lnable_params, lr=q_config.fintune_lr)

    for curr_ft_px_scale in sorted(q_config.fintune_scales):
        print(f"正在微调 scale {curr_ft_px_scale} ...")
        # 找到当前 px_scale 在 schedule 中的索引
        try:
            curr_ft_px_scale_idx = [s[1] for s in full_scale_schedule].index(curr_ft_px_scale)
        except ValueError:
            print(
                f"Warning: scale {curr_ft_px_scale_idx} 不在 schedule 中，请检查 fintune_scales 和 scale_schedule 设置是否正确。")
            exit(1)
        cycle_scale_schedule = [s for s in full_scale_schedule[:curr_ft_px_scale_idx + 1]]

        for epoch in range(num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
                pbar = tqdm.tqdm(loader, desc="微调中")
                for step, (inputs, targets) in enumerate(pbar):
                    for b in model.unregistered_blocks:
                        (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)
                    cond_BD = inputs['cond_BD'].to(device)
                    ca_kv = rebuild_ca_kv(inputs['ca_kv'], device)
                    for curr_scale_idx, curr_scale in enumerate(cycle_scale_schedule):
                        h = inputs['h_dict'][curr_scale].to(device)
                        ft_label = curr_scale[1] == curr_ft_px_scale
                        if ft_label:  # 开启 lv2_caching，避免 kv_cache 与checkpoint冲突
                            for b in model.unregistered_blocks:
                                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).not_update_cache = True
                        with torch.set_grad_enabled(ft_label):
                            for i, block_chunk in enumerate(model.block_chunks):
                                for j, block in enumerate(block_chunk.module):
                                    block_kwargs = {
                                        "x": h,
                                        "cond_BD": cond_BD,
                                        "ca_kv": ca_kv,
                                        "attn_bias_or_two_vector": None,
                                        "attn_fn": None,
                                        "scale_schedule": full_scale_schedule,
                                        "rope2d_freqs_grid": model.rope2d_freqs_grid,
                                        "scale_ind": curr_scale_idx
                                    }
                                    h = checkpoint(block, use_reentrant=False, **block_kwargs)

                        if ft_label:
                            target = targets[curr_scale].to(device)
                            loss = F.mse_loss(h, target)
                            loss.backward()
                            optimizer.step()
                            optimizer.zero_grad()
                            for b in model.unregistered_blocks:
                                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).not_update_cache = False
                            with torch.no_grad():  # 在微调后重新计算一次 cache，确保下一尺度使用的是最新的参数
                                h = inputs['h_dict'][curr_scale].to(device)
                                for i, block_chunk in enumerate(model.block_chunks):
                                    for j, block in enumerate(block_chunk.module):
                                        block_kwargs = {
                                            "x": h,
                                            "cond_BD": cond_BD,
                                            "ca_kv": ca_kv,
                                            "attn_bias_or_two_vector": None,
                                            "attn_fn": None,
                                            "scale_schedule": full_scale_schedule,
                                            "rope2d_freqs_grid": model.rope2d_freqs_grid,
                                            "scale_ind": curr_scale_idx
                                        }
                                        h = checkpoint(block, use_reentrant=False, **block_kwargs)

                            pbar.set_postfix(scale=curr_scale, loss=f"{loss.item():.4f}")

                    for b in model.unregistered_blocks:
                        (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)

    print("微调完成。")
    utils.revert_sa_forward_4ft(model)


def init_linear_4ft(model: Infinity, q_config: utils.Quant_Config, mutli_scale: bool = True):
    # utils.instead_cross_attn_forward_4ft(model)  # ca.mat_kv 每个尺度每层的输入是一样的，不需要微调
    linears = quant_utils.find_qlayers(model, layers=[torch.nn.Linear])
    lnable_params = []
    for name, param in model.named_parameters():
        param.requires_grad = False  # 先冻结所有参数
    for name in tqdm.tqdm(linears.keys(), desc="initializing Linear layers for fintune"):
        if any(s in name for s in sequential) and not any(s in name for s in skip_layers):
            linear = linears[name]
            dtype = linear.weight.data.dtype
            layer_weight_bits = q_config.w_bits
            layer_weight_sym = not (q_config.w_asym)
            if q_config.w_bits_down_proj is not None and 'ffn.fc2' in name:
                layer_weight_bits = q_config.w_bits_down_proj
            w_quantizer = quant_utils.WeightQuantizer()
            w_quantizer.configure(
                layer_weight_bits, perchannel=True, sym=layer_weight_sym, mse=False,
                groupsize=q_config.w_groupsize)
            w_quantizer.find_params_by_group(linear.weight.data)

            # 将权重替换为量化后的整数值（保持原始 dtype）
            linear.weight.data = w_quantizer.quant_only(linear.weight.data).to(dtype)
            parent_name, _, child_name = name.rpartition('.')
            parent = model.get_submodule(parent_name)
            SLinear = quant_utils.MuitlScaleLinear if mutli_scale else quant_utils.OneScaleLinear
            ms_linear = SLinear(
                linear, q_config.fintune_scales,
                q_config.w_groupsize, layer_weight_sym, int_w=True)
            setattr(parent, child_name, ms_linear)

            # 保存原始scale和zero以供初始化
            if not hasattr(ms_linear, f'init_weight_scale'):
                ms_linear.register_parameter('init_weight_scale', nn.Parameter(w_quantizer.scale.to(dtype).clone()))
                if q_config.w_asym:
                    ms_linear.register_parameter('init_weight_zero', nn.Parameter(w_quantizer.zero.to(dtype).clone()))
                else:
                    ms_linear.register_parameter('init_weight_zero', None)
            lnable_params += ms_linear.init_weight_lnable_params()

    return lnable_params


class FintuneDataLoader:
    """ 微调数据加载器，支持按模块名加载数据 """

    def __init__(self, path: str):
        self.path = path
        file_name = f"all_scale_act.pt"
        file_path = os.path.join(path, file_name)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"未找到校准数据文件: {file_path}")

        print(f"正在从 {file_path} 加载校准数据到 CPU...")
        # 加载数据到 CPU，设置 weights_only=False 以支持加载包含 numpy 或自定义结构的数据
        self.all_scale_data = torch.load(file_path, map_location='cpu', weights_only=False)

    def __len__(self):
        return self.all_scale_data['sample_num']

    def __getitem__(self, idx):
        h_dict = {key: self.all_scale_data['h_dict'][key]['input'][idx] for key in self.all_scale_data['h_dict'].keys()}
        cond_BD = self.all_scale_data['cond_BD'][idx]
        ca_kv = self.all_scale_data['ca_kv'][idx]
        output_dict = {key: self.all_scale_data['h_dict'][key]['output'][idx]
                       for key in self.all_scale_data['h_dict'].keys()}
        input_dict = {
            "h_dict": h_dict,
            "cond_BD": cond_BD,
            "ca_kv": ca_kv
        }

        return input_dict, output_dict

    def get_all_data(self):
        return self.all_scale_data
