#!/bin/bash
if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    echo "conda.sh not found; please adjust the path in img_reward.sh" >&2
    exit 1
fi

test_gen_eval() {
    # 确定环境是生成环境 var
    conda activate var
    mkdir -p ${out_dir}/images
    mkdir -p ${out_dir}/results
    torchrun --nproc_per_node=4 --master-port 29501 evaluation/gen_eval/infer4eval_ddp.py \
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
    --outdir ${out_dir}/images \
    --rewrite_prompt ${rewrite_prompt} 2>&1 | tee ${out_dir}/eval_gen_eval.log



    # 切换环境到 gen_eval
    conda activate gen_eval

    # detect objects
    ${python_ext} evaluation/gen_eval/evaluate_images.py ${out_dir}/images \
    --outfile ${out_dir}/results/det.jsonl \
    --model-config evaluation/gen_eval/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py \
    --model-path ./evaluation/gen_eval/mask2former/weights

    # accumulate results
    ${python_ext} evaluation/gen_eval/summary_scores.py ${out_dir}/results/det.jsonl > ${out_dir}/results/res.txt
    cat ${out_dir}/results/res.txt

    

    # --- low-level matrics ---
    ${python_ext} evaluation/low_level/compute_metrics.py \
        --is_gt \
        --input_root_preds ${out_dir}/images \
        --input_root_gts ${gen_eval_gts}/images \
        2>&1 | tee ${out_dir}/results/gen_eval_low-level_metrics.log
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
out_dir_root=./output/ft_${model_type}_evaluation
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
sub_fix=cfg${cfg}_tau${tau}_cfg_insertion_layer${cfg_insertion_layer}
local_qmodel_path=$1

# GenEval
rewrite_prompt=1
out_dir=${out_dir_root}/gen_eval_${sub_fix}_rewrite_prompt${rewrite_prompt}_round2_real_rewrite_$(date +%Y%m%d_%H%M%S)

gen_eval_gts=/home/shaoyuantian/program/QInfinity/data/infinity_2b_gen

test_gen_eval

rm -rf ${out_dir}/images