import math
import time
import tqdm
import torch
import torch.nn.functional as F
import os
from compress_utils import utils, quant_utils
import logging
from tools import run_infinity

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class GPTQ:
    def __init__(self, layer, end_scale: int = 64):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)  # 'cpu'
        self.nsamples = 0
        self.end_scale = end_scale

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if len(inp.shape) == 3:
            if inp.shape[1] > self.end_scale**2:
                return
            inp = inp.reshape((-1, inp.shape[-1]))

        inp = inp.t()
        # self.H = self.H.to(self.dev)
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
        # self.H = self.H.to('cpu')

    def fasterquant(
        self, blocksize=128, percdamp=.01, groupsize=-1, actorder=False, static_groups=False
    ):
        W = self.layer.weight.data.clone()
        W = W.float()

        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        H = self.H
        # del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if static_groups:
            import copy
            groups = []
            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)
                quantizer.find_params(W[:, i:(i + groupsize)])
                groups.append(quantizer)

        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            invperm = torch.argsort(perm)

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp

        while True:
            try:
                H_chol = torch.linalg.cholesky(H)
                H = H_chol
                break
            except RuntimeError:
                damp *= 2
                H[diag, diag] += damp
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if not static_groups:
                        if (i1 + i) % groupsize == 0:
                            self.quantizer.find_params(W[:, (i1 + i):(i1 + i + groupsize)])
                    else:
                        idx = i1 + i
                        if actorder:
                            idx = perm[idx]
                        self.quantizer = groups[idx // groupsize]

                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        torch.cuda.synchronize()

        if actorder:
            Q = Q[:, invperm]

        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        if torch.any(torch.isnan(self.layer.weight.data)):
            logging.warning('NaN in weights')
            import pprint
            pprint.pprint(self.quantizer.bits, self.quantizer.scale,
                          self.quantizer.zero_point if not self.quantizer.sym else None)
            raise ValueError('NaN in weights')

    def free(self):
        self.H = None
        self.Losses = None
        self.Trace = None
        torch.cuda.empty_cache()
        utils.cleanup_memory(verbos=False)


@torch.no_grad()
def inf_gptq_fwrd(infinity, vae, text_tokenizer,
                  text_encoder, prompts, q_config,
                  g_seed=None, cfg_list=[], tau_list=[],
                  scale_schedule=None, cfg_insertion_layer=-5,
                  # 下方参数默认不变
                  top_k=900, top_p=0.97, cfg_sc=3,
                  cfg_exp_k=0.0, gt_leak=0, gt_ls_Bl=None,
                  vae_type=0, gumbel=0, softmax_merge_topk=-1,
                  sampling_per_bits=1, enable_positive_prompt=0):
    '''
    From GPTQ repo 
    TODO: Make this function general to support Infinity VAR
    '''
    logging.info('-----GPTQ Quantization-----')

    # # 替换 attention 的 forward 函数为 GPTQ 版本
    # utils.instead_attn_forward_4gptq(infinity) # 直接修改模型中的 forward 函数，无需这步

    if not isinstance(cfg_list, list):
        cfg_list = [cfg_list] * len(scale_schedule)
    if not isinstance(tau_list, list):
        tau_list = [tau_list] * len(scale_schedule)

    # 将 prompt 编码，生成 text_cond_tuples
    text_cond_tuples = []
    if os.path.exists('text_cond_tuples.pt'):
        text_cond_tuples = torch.load('text_cond_tuples.pt')
    else:
        for prompt in tqdm.tqdm(prompts, desc="(GPTQ Quant.) Encoding Prompts"):
            text_cond_tuples.append(run_infinity.encode_prompt(
                text_tokenizer, text_encoder, prompt, enable_positive_prompt))
            torch.save(text_cond_tuples, 'text_cond_tuples.pt')

    torch.cuda.empty_cache()
    quantizers = {}
    sequential = ['sa.mat_qkv', 'sa.proj', 'ca.mat_q', 'ca.mat_kv',
                  'ca.proj', 'ffn.fc1', 'ffn.fc2',]
    skip_layers = ['text_proj_for_sos', 'text_proj_for_ca',
                   'lvl_embed', 'head', 'word_embed']

    linears = quant_utils.find_qlayers(infinity, layers=[torch.nn.Linear])
    handles = []
    gptqs = {}
    for name in tqdm.tqdm(linears.keys(), desc="(GPTQ Quant.) Registering Hooks"):
        if any(s in name for s in sequential) and not any(s in name for s in skip_layers):
            # print(f'{name}', end='  ', flush=True)
            layer_weight_bits = q_config.w_bits
            layer_weight_sym = not (q_config.w_asym)
            if q_config.w_bits_down_proj is not None and 'ffn.fc2' in name:
                layer_weight_bits = q_config.w_bits_down_proj
            gptqs[name] = GPTQ(linears[name], end_scale=q_config.cali_end_scale)
            gptqs[name].quantizer = quant_utils.WeightQuantizer()
            gptqs[name].quantizer.configure(
                layer_weight_bits, perchannel=True, sym=layer_weight_sym, mse=q_config.w_clip
            )

            def add_batch(name):
                def tmp(_, inp, out):
                    gptqs[name].add_batch(inp[0].data, out.data)
                return tmp
            handles.append(linears[name].register_forward_hook(add_batch(name)))

    for idxp, text_cond_tuple in enumerate(tqdm.tqdm(text_cond_tuples, desc="(GPTQ Quant.) Forwarding to compute Hessian")):
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=True):
            _ = infinity.autoregressive_infer_cfg(
                vae=vae,
                scale_schedule=scale_schedule,
                label_B_or_BLT=text_cond_tuple, g_seed=g_seed,
                B=1, negative_label_B_or_BLT=None, force_gt_Bhw=None,
                cfg_sc=cfg_sc, cfg_list=cfg_list, tau_list=tau_list, top_k=top_k, top_p=top_p,
                returns_vemb=1, ratio_Bl1=None, gumbel=gumbel, norm_cfg=False,
                cfg_exp_k=cfg_exp_k, cfg_insertion_layer=cfg_insertion_layer,
                vae_type=vae_type, softmax_merge_topk=softmax_merge_topk,
                ret_img=True, trunk_scale=1000,
                gt_leak=gt_leak, gt_ls_Bl=gt_ls_Bl, inference_mode=True,
                sampling_per_bits=sampling_per_bits,
            )
    for h in handles:
        h.remove()
    for name in tqdm.tqdm(gptqs.keys(), desc="(GPTQ Quant.) Quantizing Layers"):
        # print(f'{name}', end='  ', flush=True)
        layer_w_groupsize = q_config.w_groupsize
        gptqs[name].fasterquant(
            percdamp=q_config.percdamp, groupsize=layer_w_groupsize,
            actorder=q_config.act_order, static_groups=q_config.w_static_groups
        )
        quantizers[name] = gptqs[name].quantizer
        gptqs[name].free()
    del gptqs, handles
    # # 还原 attention 的 forward 函数
    # utils.revert_attn_forward_4gptq(infinity)
    torch.cuda.empty_cache()
    utils.cleanup_memory(verbos=True)
    logging.info('-----GPTQ Quantization Done-----')
    return quantizers


@torch.no_grad()
def rtn_fwrd(model, dev, args):

    block_chunks = model.block_chunks
    torch.cuda.empty_cache()

    quantizers = {}
    static_groups = args.w_static_groups
    groupsize = args.w_groupsize

    for i in tqdm.tqdm(range(len(block_chunks)), desc="(RtN Quant.) Block Chunks"):
        block_chunk = block_chunks[i]  # .to(dev)

        subset = quant_utils.find_qlayers(block_chunk,
                                          layers=[torch.nn.Linear])

        for name in subset:
            layer_weight_bits = args.w_bits
            if 'head' in name or 'word_embed' in name:
                layer_weight_bits = 16
                print(f'Skipping quantization for layer: {name}')
                continue
            if args.w_bits_down_proj is not None and 'fc2' in name:
                layer_weight_bits = args.w_bits_down_proj

            quantizer = quant_utils.WeightQuantizer()
            quantizer.configure(
                layer_weight_bits, perchannel=True, sym=not (args.w_asym), mse=args.w_clip
            )
            W = subset[name].weight.data

            if groupsize != -1:
                if static_groups:
                    assert W.shape[1] % groupsize == 0, "Weight matrix columns must be divisible by groupsize for static groups"
                    groups = []
                    for j in range(0, W.shape[1], groupsize):
                        group_quantizer = quant_utils.WeightQuantizer()
                        group_quantizer.configure(
                            layer_weight_bits, perchannel=True,
                            sym=not (args.w_asym), mse=args.w_clip
                        )
                        group_quantizer.find_params(W[:, j:j + groupsize])
                        groups.append(group_quantizer)
                else:
                    groups = None

                for j in range(0, W.shape[1], groupsize):
                    if not static_groups:
                        quantizer.find_params(W[:, j:j + groupsize])
                        quantized_w = quantizer.quantize(W[:, j:j + groupsize])
                    else:
                        quantized_w = groups[j // groupsize].quantize(W[:, j:j + groupsize])
                    W[:, j:j + groupsize] = quantized_w

            else:
                quantizer.find_params(W)
                W = quantizer.quantize(W)

            subset[name].weight.data = W.to(next(iter(block_chunk.parameters())).dtype)
            quantizers['model.layers.%d.%s' % (i, name)] = quantizer

        # block_chunks[i] = block_chunk.cpu()
        torch.cuda.empty_cache()
        del block_chunk

    utils.cleanup_memory(verbos=True)
    return quantizers
