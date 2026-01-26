import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn.functional as F
import tqdm

from infinity.models.infinity import Infinity
from infinity.models.basic import *
from compress_utils import quant_utils, utils
from tools.run_infinity import *

sequential = ['sa.mat_qkv', 'sa.proj', 'ca.mat_q',
              'ca.proj', 'ffn.fc1', 'ffn.fc2',]
skip_layers = ['text_proj_for_sos', 'text_proj_for_ca',
               'lvl_embed', 'head', 'word_embed'
               'ca.mat_kv',]  # ca.mat_kv 每个尺度每层的输入是一样的，不需要微调


def recursive_to(data, device):
    """ 递归地将数据（包括嵌套的 tuple/list）移动到指定设备 """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, (list, tuple)):
        return type(data)(recursive_to(x, device) for x in data)
    return data


def fintune_scale(model: Infinity, device: str, q_config: utils.Quant_Config, full_scale_schedule: list):
    """ 微调量化后模型的scale参数以提升性能 """
    model.to(device)
    model.eval()

    num_epochs = q_config.fintune_epochs
    batch_size = q_config.fintune_batch_size

    init_linear_4ft(model, q_config)
    for px_scale in q_config.fintune_scales:
        print(f"正在微调 scale {px_scale} ...")

        # 找到当前 px_scale 在 schedule 中的索引
        try:
            si = [s[1] for s in full_scale_schedule].index(px_scale)
        except ValueError:
            print(f"Warning: scale {px_scale} 不在 schedule 中，跳过")
            continue

            # 加载微调数据
        data_loader = FintuneDataLoader(
            path=q_config.fintune_data_path,
            px_scale=px_scale)
        loader = torch.utils.data.DataLoader(
            data_loader, batch_size=batch_size, shuffle=True)

        # 提前将共享数据移动到设备
        cond_BD = data_loader.get_cond_BD()
        if cond_BD is not None:
            cond_BD = cond_BD.to(device)
        ca_kv = data_loader.get_ca_kv()
        if ca_kv is not None:
            ca_kv = recursive_to(ca_kv, device)

        learnable_params = set_learnable_scales(model, px_scale, q_config)
        optimizer = torch.optim.AdamW([param for _, param in learnable_params],
                                      lr=q_config.fintune_lr)
        for epoch in range(num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            with torch.amp.autocast(device_type=device):
                for step, (inputs, targets) in enumerate(tqdm.tqdm(loader, desc="微调中")):
                    last_stage = inputs.to(device)
                    targets = targets.to(device)

                    optimizer.zero_grad()
                    # 逐层运行以支持梯度回传
                    h = last_stage
                    for i, block_chunk in enumerate(model.block_chunks):
                        for j, block in enumerate(block_chunk.module):
                            h = block(x=h, cond_BD=cond_BD, ca_kv=ca_kv,
                                      attn_bias_or_two_vector=None,
                                      attn_fn=None,
                                      scale_schedule=full_scale_schedule,
                                      rope2d_freqs_grid=model.rope2d_freqs_grid,
                                      scale_ind=si)

                    loss = F.mse_loss(h, targets)
                    loss.backward()
                    optimizer.step()

                    if step % 10 == 0:
                        print(f"Step {step}, Loss: {loss.item():.6f}")


def init_linear_4ft(model: Infinity, q_config: utils.Quant_Config):
    # utils.instead_cross_attn_forward_4ft(model)  # ca.mat_kv 每个尺度每层的输入是一样的，不需要微调
    linears = quant_utils.find_qlayers(model, layers=[torch.nn.Linear])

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


def set_learnable_scales(model: Infinity, px_scale: int, q_config: utils.Quant_Config):
    lnable_params = []
    ms_linears = quant_utils.find_qlayers(model, layers=[quant_utils.MuitlScaleLinear])
    for name in tqdm.tqdm(ms_linears.keys(), desc="registering learnable scales"):
        if any(s in name for s in sequential) and not any(s in name for s in skip_layers):
            ms_linear = ms_linears[name]
            assert isinstance(
                ms_linear, quant_utils.MuitlScaleLinear), f"线性层 {name} 不是 MuitlScaleLinearTrainer 类型"

            # 注册可学习的 scale
            ms_linear.register_parameter(f'{px_scale}_weight_scale', nn.Parameter(ms_linear.init_weight_scale.clone()))
            lnable_params.append((name, getattr(ms_linear, f'{px_scale}_weight_scale')))

            if q_config.w_asym:  # 如果是非对称量化，注册可学习的 zero_point
                ms_linear.register_parameter(f'{px_scale}_weight_zero',
                                             nn.Parameter(ms_linear.init_weight_zero.clone()))
                lnable_params.append((name, getattr(ms_linear, f'{px_scale}_weight_zero')))
            else:
                ms_linear.register_parameter(f'{px_scale}_weight_zero', None)  # 显式设置为 None

    return lnable_params


class FintuneDataLoader:
    """ 微调数据加载器，支持按模块名加载数据 """

    def __init__(self, path: str, px_scale: int):
        self.path = path
        self.px_scale = px_scale

        # 构造文件名，例如 scale_1_act.pt
        file_name = f"scale_{px_scale}_act.pt"
        file_path = os.path.join(path, file_name)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"未找到校准数据文件: {file_path}")

        print(f"正在从 {file_path} 加载校准数据到 CPU...")
        # 加载数据到 CPU，设置 weights_only=False 以支持加载包含 numpy 或自定义结构的数据
        self.data = torch.load(file_path, map_location='cpu', weights_only=False)
        self.inputs = torch.cat(self.data['input'], dim=0) if isinstance(
            self.data['input'], list) else self.data['input']
        self.cond_BD = self.data.get('cond_BD', None)
        self.ca_kv = self.data.get('ca_kv', None)
        self.outputs = torch.cat(self.data['output'], dim=0) if isinstance(
            self.data['output'], list) else self.data['output']
        assert self.inputs.shape[0] == self.outputs.shape[0], "输入输出样本数不匹配"

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.outputs[idx]

    def get_all_data(self):
        return self.data

    def get_cond_BD(self):
        return self.cond_BD

    def get_ca_kv(self):
        return self.ca_kv
