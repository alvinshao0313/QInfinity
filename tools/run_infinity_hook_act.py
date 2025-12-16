import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
import sys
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

from infinity.models.infinity import Infinity
from infinity.models.basic import *
import PIL.Image as PImage
from torchvision.transforms.functional import to_tensor
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
import matplotlib.pyplot as plt
import random
from compress_utils import quant_utils, cali_utils, utils
from tools.run_infinity import *
from infinity.models.pipeline import InfinityPipeline


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--prompt', type=str, default='a dog')
    parser.add_argument('--save_file', type=str, default='./tmp.jpg')
    parser.add_argument('--save_qmodel_path', type=str, default='./Qmodel',
                        help='Path to save quantized model')
    parser.add_argument('--quant_config', type=str, default='./q_config/quant_config.json',)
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

    pipe = InfinityPipeline.from_pretrained(**args,
                                            device="cuda",
                                            torch_dtype=torch.bfloat16,
                                            )

    q_config = utils.Quant_Config.from_file(args.quant_config)
    processor = cali_utils.MJHQDataProcessor(
        dataset_path=cali_utils.josn_path, dataset_id=q_config.cali_datasets)
    random.seed(42)
    prompts = processor.get_prompts(category=q_config.category, num_samples=q_config.cali_num_samples)

    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    for prompt in enumerate(prompts,):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                images = pipe(
                    prompt=prompts,
                    cfg_scale=3.0,
                    tau=0.5,
                    seed=1,
                    top_k=900,
                    top_p=0.97
                )
