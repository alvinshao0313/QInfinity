#!/bin/bash

if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    echo "conda.sh not found; please adjust the path in img_reward.sh" >&2
    exit 1
fi

infer_eval_image_reward() {
    # 确定环境是生成环境 var
    conda activate var
    
    mkdir -p ${out_dir}/images
    # step 1, infer images
    torchrun --nproc_per_node=4 evaluation/image_reward/infer4eval_ddp.py \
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
    --local_qmodel_path ${local_qmodel_path} \
    --apply_spatial_patchify ${apply_spatial_patchify} \
    --cfg_insertion_layer ${cfg_insertion_layer} \
    --outdir  ${out_dir}/images 2>&1 | tee ${out_dir}/eval_image_reward.log

    # 切换环境到 img_reward
    conda activate img_reward

    # step 2, compute image reward
    ${python_ext} evaluation/image_reward/cal_imagereward.py \
    --meta_file ${out_dir}/images/metadata.jsonl \
    --results_path ${out_dir}/results
}


python_ext=python3
pip_ext=pip3

# set arguments for inference
pn=1M
model_type=infinity_2b
use_scale_schedule_embedding=0
use_bit_label=1
checkpoint_type='torch'
infinity_model_path=/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_2b_reg.pth
out_dir_root=output/ft_${model_type}_evaluation
vae_type=32
vae_path=/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_vae_d32reg.pth
cfg=4
tau=1
rope2d_normalized_by_hw=2
add_lvl_embeding_only_first_block=1
rope2d_each_sa_layer=1
text_encoder_ckpt=/home/shaoyuantian/program/pretrained_models/infinity/flan-t5-xl
text_channels=2048
apply_spatial_patchify=0
cfg_insertion_layer=0
sub_fix=cfg${cfg}_tau${tau}_cfg_insertion_layer${cfg_insertion_layer}_$(date +%Y%m%d_%H%M%S)
local_qmodel_path=$1

# ImageReward
out_dir=${out_dir_root}/image_reward_${sub_fix}

infer_eval_image_reward

rm -rf ${out_dir}/images
