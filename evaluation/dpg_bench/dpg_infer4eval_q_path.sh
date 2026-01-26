
if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    echo "conda.sh not found; please adjust the path in img_reward.sh" >&2
    exit 1
fi

# set arguments for inference

# model_type=infinity_8b
model_type=infinity_2b

out_dir_root=./output/ft_${model_type}_evaluation
if [ "$model_type" == "infinity_2b" ]; then
    checkpoint_type='torch'
    infinity_model_path=/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_2b_reg.pth
    vae_type=32
    vae_path=/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_vae_d32reg.pth
    apply_spatial_patchify=0
    cfg=4
    tau=1
elif [ "$model_type" == "infinity_8b" ]; then
    checkpoint_type='torch_shard'
    infinity_model_path=/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_8b_weightss
    vae_type=14
    vae_path=/home/shaoyuantian/program/pretrained_models/infinity/Infinity/infinity_vae_d56_f8_14_patchify.pth
    apply_spatial_patchify=1
    cfg=4
    tau=1
else
    echo "Unknown model_type '$model_type'"
    echo "Support model_type: 'infinity_2b', 'infinity_8b'"
    exit 1
fi

pn=1M
use_scale_schedule_embedding=0
use_bit_label=1
rope2d_normalized_by_hw=2
add_lvl_embeding_only_first_block=1
rope2d_each_sa_layer=1
text_encoder_ckpt=/home/shaoyuantian/program/pretrained_models/infinity/flan-t5-xl
text_channels=2048
cfg_insertion_layer=0
sub_fix=cfg${cfg}_tau${tau}_cfg_insertion_layer${cfg_insertion_layer}_$(date +%Y%m%d_%H%M%S)
local_qmodel_path=$1


# DPG-Bench
out_dir=${out_dir_root}/dpg-bench_${sub_fix}
mkdir -p ${out_dir}

# --- run inference ---
# single GPU
# python evaluation/dpg_bench/infer4dpg.py \
# mutil GPUs

conda activate var

torchrun --nproc_per_node=4 evaluation/dpg_bench/infer4dpg_ddp.py \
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
    --local_qmodel_path ${local_qmodel_path} \
    --text_channels ${text_channels} \
    --apply_spatial_patchify ${apply_spatial_patchify} \
    --cfg_insertion_layer ${cfg_insertion_layer} \
    --outdir ${out_dir}/images 2>&1 | tee ${out_dir}/inference_dpg-bench.log


# --- calculate metrics ---
conda activate dpg_bench

IMAGE_ROOT_PATH=${out_dir}/images
RESOLUTION=1024
PIC_NUM=${PIC_NUM:-4}
PROCESSES=${PROCESSES:-4}   # default GPU number
PORT=${PORT:-29500}

# export MODELSCOPE_CACHE="/home/shaoyuantian/program/pretrained_models/modelscope_cache"
# mkdir -p $MODELSCOPE_CACHE

accelerate launch --num_machines 1 --num_processes $PROCESSES --multi_gpu --mixed_precision "fp16" --main_process_port $PORT \
    evaluation/dpg_bench/compute_dpg_bench.py \
    --image-root-path $IMAGE_ROOT_PATH \
    --resolution $RESOLUTION \
    --pic-num $PIC_NUM \
    --vqa-model mplug 2>&1 | tee ${out_dir}/matrics_dpg-bench.log

# single GPU
# python evaluation/dpg_bench/compute_dpg_bench.py \
#   --image-root-path $IMAGE_ROOT_PATH \
#   --resolution $RESOLUTION \
#   --pic-num $PIC_NUM \
#   --vqa-model mplug

# conda deactivate
rm -rf ${out_dir}/images
