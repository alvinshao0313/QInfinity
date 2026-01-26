import math
import torch
import torch.nn as nn
from compress_utils import utils
from torchao.quantization import int4_weight_only


def get_minq_maxq(bits, sym):
    if sym:
        maxq = torch.tensor(2**(bits - 1) - 1)
        minq = -maxq - 1
    else:
        maxq = torch.tensor(2**bits - 1)
        minq = 0

    return minq, maxq


def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero


def asym_dequant(q, scale, zero):
    return scale * (q - zero)


def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))


def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
    return q, scale


def sym_dequant(q, scale):
    return scale * q


def sym_quant_dequant(x, scale, maxq):
    return sym_dequant(*sym_quant(x, scale, maxq))


def two_compl(x, bits: int):
    return torch.where(x < 0, 2 ** bits + x, x)

# Pack the int tensor. Each uint8 stores two int4 value.


def pack_i4(q):
    assert torch.is_signed(q), 'The tensor to be packed should be signed int'
    minq, maxq = get_minq_maxq(4, True)
    assert torch.all(torch.logical_and(q >= minq, q <= maxq))

    q_i8 = two_compl(q.to(dtype=torch.int8), 4).to(torch.uint8)
    q_i4 = q_i8[:, 0::2] | (q_i8[:, 1::2] << 4)
    return q_i4


# Unpack the quantized int4 tensor (stored in uint8) into int32 tensor.
def unpack_i4(x: torch.Tensor):
    assert x.dtype == torch.uint8, 'The tensor to be unpacked should be stored in uint8'

    out_shape = list(x.shape)
    out_shape[-1] *= 2  # Each uint8 packs two numbers

    # Low 4 bits
    x0 = (x & 0x0f).to(torch.int8)
    x0[x0 >= 8] -= 16
    x0 = x0.view(-1, x0.shape[-1])

    # High 4 bits
    x1 = ((x & 0xf0) >> 4).to(torch.int8)
    x1[x1 >= 8] -= 16
    x1 = x1.view(-1, x1.shape[-1])

    out = torch.empty(out_shape, device=x.device, dtype=torch.int32)
    out = out.view(-1, out.shape[-1])
    # Interleaving
    out[:, 0::2] = x0
    out[:, 1::2] = x1

    return out.view(out_shape)


class ActQuantizer(torch.nn.Module):

    '''
        A class for quantizing the activations. We only support (both sym. and asym.) per-token quantization
        for the activations.
    '''

    def __init__(self):
        super(ActQuantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(1))
        self.register_buffer('zero', torch.zeros(1))
        self.bits = 16

    def free(self):
        self.zero = None
        self.scale = None

    def forward(self, x):
        x_dtype = x.dtype

        if self.bits == 16:
            return x

        self.find_params(x)  # 首次量化参数计算

        if self.residual:
            if self.sym:
                tmp_q = sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)

                self.find_params(x - tmp_q)  # 为残差重新计算参数
                residual_q = sym_quant_dequant(x - tmp_q, self.scale, self.maxq).to(x_dtype)
                return tmp_q + residual_q
            else:
                tmp_q = asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)

                self.find_params(x - tmp_q)  # 为残差重新计算参数
                residual_q = asym_quant_dequant(x - tmp_q, self.scale, self.zero, self.maxq).to(x_dtype)
                return tmp_q + residual_q
        elif self.sym:
            return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
        else:
            return asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)

    # Different from `forward`, this method returns quantized integers, scales (and zeros if asymmetric).
    def quantize(self, x):
        if self.sym:
            return sym_quant(x, self.scale, self.maxq)
        else:
            return asym_quant(x, self.scale, self.zero, self.maxq)

    def configure(self, bits,
                  groupsize=-1,
                  sym=False,
                  clip_ratio=1.0,
                  residual=False):
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = bits
        self.groupsize = groupsize
        self.sym = sym
        self.clip_ratio = clip_ratio
        assert self.clip_ratio <= 1 and self.clip_ratio > 0, 'Clip ratio should be in (0, 1]'
        self.residual = residual

    def find_params_per_token_groupwise(self, x):
        init_shape = x.shape
        reshaped_x = x.reshape(-1, x.shape[-2], x.shape[-1] // self.groupsize, self.groupsize)

        xmax = torch.amax(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        xmin = torch.amin(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = xmax / self.maxq
            self.scale[tmp] = 1
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        self.scale = self.scale.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
        self.zero = self.zero.repeat(1, 1, 1, self.groupsize).reshape(init_shape)

    def find_params(self, x):
        if self.bits == 16:
            return

        dev = x.device
        self.maxq = self.maxq.to(dev)

        init_shape = x.shape

        if self.groupsize > 0:
            # group-wise per-token quantization
            self.find_params_per_token_groupwise(x)
            # utils.cleanup_memory(verbos=False)    # QuaRot 源码,不要加会导致推理时间X10
            return

        reshaped_x = x.reshape((-1, x.shape[-1]))

        tmp = torch.zeros(reshaped_x.shape[0], device=dev)
        xmin = torch.minimum(reshaped_x.min(1)[0], tmp) * self.clip_ratio
        xmax = torch.maximum(reshaped_x.max(1)[0], tmp) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = (xmax / self.maxq).unsqueeze(1).repeat(1, reshaped_x.shape[-1])
            self.scale[tmp] = 1
            self.scale = self.scale.reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

            self.scale = self.scale.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
            self.zero = self.zero.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)


class ActQuantWrapper(torch.nn.Module):
    '''
        This class is a wrapper for the activation quantization.
        We extract the FP features in the forward pass and quantize the rest using
        the self.quantizer object.
        If a rotation Q is provided, the weight matrix will be rotated,
        a pre-forward hook will be registerd to rotate the activation before quantization.
    '''

    def __init__(self, module: torch.nn.Linear):
        super(ActQuantWrapper, self).__init__()
        assert isinstance(module, torch.nn.Linear)
        self.module = module
        self.weight = module.weight
        self.bias = module.bias
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()

    def extra_repr(self) -> str:
        str_ = f'Input Quantizer Bits: {self.quantizer.bits}'
        if self.quantizer.bits < 16:
            str_ += f' (Asymmetric Per-Token)' if not self.quantizer.sym else f' (Symmetric Per-Token)'

        str_ += f'\nOutput Quantizer Bits: {self.out_quantizer.bits}'
        if self.out_quantizer.bits < 16:
            str_ += f' (Asymmetric Per-Token)' if not self.out_quantizer.sym else f' (Symmetric Per-Token)'

        return str_

    def forward(self, x):
        x_dtype = x.dtype

        if self.quantizer.bits < 16:  # Quantize Activation
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)

        if self.out_quantizer.bits < 16:  # Quantize the output, if needed
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x


class WeightQuantizer(torch.nn.Module):
    '''From GPTQ Repo'''

    def __init__(self, shape=1):
        super(WeightQuantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(shape))
        self.register_buffer('zero', torch.zeros(shape))

    def configure(
        self,
        bits, perchannel=False, sym=True,
        mse=False, norm=2.4, grid=100, maxshrink=.8,
        groupsize=-1, static_groups=False
    ):
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        if sym:
            self.maxq = torch.tensor(2**(bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

        self.groupsize = groupsize
        self.static_groups = static_groups

    def find_params(self, x):
        if self.bits == 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin.masked_fill(tmp, -1)
            xmax.masked_fill(tmp, +1)
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        if self.mse:
            best = torch.full([x.shape[0]], float('inf'), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                if self.sym:
                    scale1 = xmax1 / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    q = sym_quant_dequant(x, scale1.unsqueeze(1), self.maxq)
                else:
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(x, scale1.unsqueeze(1),
                                           zero1.unsqueeze(1), self.maxq)

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]

        if not self.perchannel:
            tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)
        return

    def find_params_by_group(self, x):
        # 1. 记录原始形状和状态
        org_shape = x.shape
        groupsize = self.groupsize if self.groupsize > 0 else org_shape[1]

        # 2. 将权重重塑为 (总组数, 每组大小)
        # 这样每一行就是一个独立的量化单元
        x_grouped = x.reshape(-1, groupsize)

        # 3. 临时开启 perchannel 模式并调用 find_params
        # 在 find_params 看来，x_grouped 的每一行就是一个 "channel"
        old_perchannel = self.perchannel
        self.perchannel = True
        self.find_params(x_grouped)
        self.perchannel = old_perchannel

        # 此时 self.scale 的形状是 (总组数, 1) 重塑形状 .repeat(1, groupsize).reshape(org_shape)
        return

    # TODO: This should be better refactored into `forward`, which applies quantize and dequantize. A new method `quantize` should be added (if needed) to return the quantized integers and scales, like in ActQuantizer.
    def quant_then_fuse(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            if self.sym:
                return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
            return asym_quant_dequant(x, self.scale, self.zero,
                                      self.maxq).to(x_dtype)
        return x

    def quant_only(self, x):
        if self.ready() and self.bits < 16:
            org_shape = x.shape
            # 如果是分组量化，先 reshape 进行量化，再 view 回去
            if self.groupsize > 0:
                x_in = x.reshape(-1, self.groupsize)
            else:
                x_in = x

            if self.sym:
                q = sym_quant(x_in, self.scale, self.maxq)[0]
            else:
                q = asym_quant(x_in, self.scale, self.zero, self.maxq)[0]

            return q.reshape(org_shape)
        return x

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)


def add_actquant(module, name='', layers=[torch.nn.Linear,
                                          ActQuantWrapper]):
    if isinstance(module, ActQuantWrapper):
        return
    for attr in dir(module):
        tmp = getattr(module, attr)
        if type(tmp) in layers:
            setattr(module, attr, ActQuantWrapper(tmp))
        if type(tmp) == torch.nn.Sequential:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.Sequential(*replaced))
        if type(tmp) == torch.nn.ModuleList:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.ModuleList(replaced))
    for name1, child in module.named_children():
        add_actquant(child, name + '.' + name1 if name != '' else name1, layers)


def find_qlayers(module, layers=[torch.nn.Linear,
                                 ActQuantWrapper], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_qlayers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


def model_add_accquant(model, quant_config):
    add_actquant(model)
    qlayers = find_qlayers(model, layers=[ActQuantWrapper])
    if quant_config.a_bits < 16:
        qlayers = find_qlayers(model, layers=[ActQuantWrapper])
        down_proj_groupsize = -1
        if quant_config.a_groupsize > 0:
            down_proj_groupsize = quant_config.a_groupsize

        for name in qlayers:
            layer_input_bits = quant_config.a_bits
            layer_groupsize = quant_config.a_groupsize
            layer_a_sym = not (quant_config.a_asym)
            layer_a_clip = quant_config.a_clip_ratio
            residual = quant_config.a_residual
            if 'head' in name or 'text' in name or 'word_embed' in name:  # Skip head quantization
                layer_input_bits = 16
                continue
            if 'fc2' in name:  # Set the down_proj precision
                if quant_config.a_bits_down_proj is not None:
                    layer_input_bits = quant_config.a_bits_down_proj
                layer_groupsize = down_proj_groupsize

            qlayers[name].quantizer.configure(bits=layer_input_bits,
                                              groupsize=layer_groupsize,
                                              sym=layer_a_sym,
                                              clip_ratio=layer_a_clip,
                                              residual=residual)
    model = model.to('cuda')
    return model


from torchao.quantization.utils import unpack_tinygemm_scales_and_zeros, pack_tinygemm_scales_and_zeros


class MultiScaleLinear4TorchAo(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear):
        super(MultiScaleLinear4TorchAo, self).__init__()
        assert isinstance(linear, torch.nn.Linear)
        self.linear = linear
        self.scale_index = []
        self.scales = {}

    def forward(self, x, scale_idx):
        if scale_idx in self.scale_index:
            self.modify_quantized_params(
                self.linear.weight,
                self.scales[scale_idx]['scale'],
                self.scales[scale_idx]['zero_point']
            )
        return self.linear(x)

    def modify_quantized_params(self, weight, new_scale, new_zero_point):
        """
        修改 version=1 (TensorCoreTiledLayout) 量化层的 scale 和 zero_point
        """
        # 确保是 TensorCoreTiledLayout 的实现
        if not hasattr(weight, "tensor_impl") or not hasattr(weight.tensor_impl, "scale_and_zero"):
            print("Not a TensorCoreTiledLayout quantized layer")
            return

        # 1. 解包
        packed_params = weight.tensor_impl.scale_and_zero
        scale, zero_point = unpack_tinygemm_scales_and_zeros(packed_params)

        # 2. 验证新参数的形状是否匹配
        if scale.shape != new_scale.shape or zero_point.shape != new_zero_point.shape:
            raise ValueError("New scale and zero_point must match the original shape.")

        # 3. 重新打包
        # 注意：需要保持原始的数据类型
        new_packed = pack_tinygemm_scales_and_zeros(new_scale, new_zero_point, scale.dtype)

        # 4. 赋值回去
        weight.tensor_impl.scale_and_zero = new_packed


class MuitlScaleLinear(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear,
                 fintune_scales: list, group_size: int, sym: bool, int_w: bool = False):
        super(MuitlScaleLinear, self).__init__()
        self.linear = linear
        assert int_w, "先将linear量化为整数权重"
        self.fintune_scales = fintune_scales  # 支持的scale列表, 一个int list
        self.group_size = group_size
        self.sym = sym

    def forward(self, x, patch_len=None):
        patch_len = x.shape[1] if patch_len is None else patch_len
        shape = self.linear.weight.shape
        if int(math.sqrt(patch_len)) in self.fintune_scales:
            scale = int(math.sqrt(patch_len))
            w_scale = getattr(self, f's{scale}_weight_scale')
            w_zero = getattr(self, f's{scale}_weight_zero', None)
            dq_w = sym_dequant(self.linear.weight.data.reshape(-1, self.group_size), w_scale).reshape(
                shape) if w_zero is None else asym_dequant(self.linear.weight.data.reshape(-1, self.group_size), w_scale, w_zero).reshape(shape)
            output = torch.nn.functional.linear(x, dq_w, self.linear.bias)
            return output
        else:
            w_scale = getattr(self, f'init_weight_scale')
            w_zero = getattr(self, f'init_weight_zero', None)
            dq_w = sym_dequant(self.linear.weight.data.reshape(-1, self.group_size), w_scale).reshape(
                shape) if w_zero is None else asym_dequant(self.linear.weight.data.reshape(-1, self.group_size), w_scale, w_zero).reshape(shape)
            output = torch.nn.functional.linear(x, dq_w, self.linear.bias)
            return output

    def init_weight_lnable_params(self):
        w_scale = getattr(self, f'init_weight_scale')
        w_zero = getattr(self, f'init_weight_zero', None)
        learnable_scales = []
        for scale in self.fintune_scales:
            setattr(self, f's{scale}_weight_scale', nn.Parameter(w_scale.clone()))
            learnable_scales.append(getattr(self, f's{scale}_weight_scale'))
            if w_zero is not None:
                setattr(self, f's{scale}_weight_zero', nn.Parameter(w_zero.clone()))
                learnable_scales.append(getattr(self, f's{scale}_weight_zero'))
            else:
                setattr(self, f's{scale}_weight_zero', None)
        return learnable_scales


class OneScaleLinear(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear,
                 fintune_scales: list, group_size: int, sym: bool, int_w: bool = False):
        super(OneScaleLinear, self).__init__()
        self.linear = linear
        assert int_w, "先将linear量化为整数权重"
        self.fintune_scales = fintune_scales  # 支持的scale列表, 一个int list
        self.group_size = group_size
        self.sym = sym

    def forward(self, x, patch_len=None):
        patch_len = x.shape[1] if patch_len is None else patch_len
        shape = self.linear.weight.shape
        w_scale = getattr(self, f'init_weight_scale')
        w_zero = getattr(self, f'init_weight_zero', None)
        dq_w = sym_dequant(self.linear.weight.data.reshape(-1, self.group_size), w_scale).reshape(
            shape) if w_zero is None else asym_dequant(self.linear.weight.data.reshape(-1, self.group_size), w_scale, w_zero).reshape(shape)
        output = torch.nn.functional.linear(x, dq_w, self.linear.bias)
        return output

    def init_weight_lnable_params(self):
        learnable_scales = []
        learnable_scales.append(getattr(self, f'init_weight_scale'))
        if getattr(self, f'init_weight_zero', None) is not None:
            learnable_scales.append(getattr(self, f'init_weight_zero'))
        return learnable_scales
