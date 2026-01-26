#!/bin/bash

# set arguments for inference
pn=1M
use_scale_schedule_embedding=0
use_bit_label=1
cfg=4
rope2d_normalized_by_hw=2
add_lvl_embeding_only_first_block=1
rope2d_each_sa_layer=1
text_encoder_ckpt=/home/shaoyuantian/program/pretrained_models/infinity/flan-t5-xl
text_channels=2048

prompt="a beautifual Chinese woman in her late 30s, wearing a suit and tie, looking at the camera"

# --- infinity 2b ---
model_type=infinity_2b
vae_type=32
tau=0.5
checkpoint_type='torch'
apply_spatial_patchify=0

vae_path=/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_vae_d32reg.pth
infinity_model_path=./act_max_gptq/infinity_2b_W4gptq_G128Asy_20260106_030650/infinity_2b_W4gptq_G128Asy_model.pth
local_qmodel_path=/home/shaoyuantian/program/QInfinity/rtn_ft_all/infinity_2b_W4rtn_G128Asy_20260106_065140/infinity_2b_W4rtn_G128Asy_model.pth


# --- infinity 8b ---
# model_type = 'infinity_8b'
# vae_type = 14
# apply_spatial_patchify = 1
# checkpoint_type = 'torch_shard'
# tau = 1

# infinity_model_path = "/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_8b_weights"
# vae_path = '/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_vae_d56_f8_14_patchify.pth'


# run inference
python3 tools/run_infinity.py \
--cfg ${cfg} \
--tau ${tau} \
--pn ${pn} \
--model_path ${infinity_model_path} \
--vae_type ${vae_type} \
--vae_path ${vae_path} \
--add_lvl_embeding_only_first_block ${add_lvl_embeding_only_first_block} \
--use_bit_label ${use_bit_label} \
--model_type ${model_type} \
--rope2d_each_sa_layer ${rope2d_each_sa_layer} \
--rope2d_normalized_by_hw ${rope2d_normalized_by_hw} \
--use_scale_schedule_embedding ${use_scale_schedule_embedding} \
--cfg ${cfg} \
--tau ${tau} \
--checkpoint_type ${checkpoint_type} \
--text_encoder_ckpt ${text_encoder_ckpt} \
--text_channels ${text_channels} \
--apply_spatial_patchify ${apply_spatial_patchify} \
--prompt "${prompt}" \
--local_qmodel_path ${local_qmodel_path} \
--seed 1 \
--save_file tmp.jpg
