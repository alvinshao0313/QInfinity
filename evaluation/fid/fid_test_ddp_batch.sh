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

out_dir_root=./output/${model_type}_evaluation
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

# DDP Settings
NUM_GPUS=2
MASTER_PORT=$(shuf -n 1 -i 10000-65535)

python_ext=python3
batch_size=6

test_fid() {
    # step 1, infer images using DDP with Batching
    # Using torchrun for distributed execution
    torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} evaluation/fid/comprehensive_infer_ddp_batch.py \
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
    --cfg_insertion_layer ${cfg_insertion_layer} \
    --coco30k_prompts ${coco30k_prompts} \
    --save4fid_eval $((1 - coco30k_prompts)) \
    --jsonl_filepath "${jsonl_filepath}" \
    --long_caption_fid ${long_caption_fid} \
    --out_dir  ${out_dir} \
    --batch_size ${batch_size} \

    # step 2, compute fid (runs on single process)
    ${python_ext} evaluation/fid/fid_score.py \
    ${out_dir}/pred \
    ${gt_path} | tee ${out_dir}/log.txt
}

conda activate fid

# Configuration for ImageNet (example)
# long_caption_fid=1
# jsonl_filepath="data/imagenet_val.jsonl"
# coco30k_prompts=0

imagenet_size=256

# Configuration for COCO (default)
long_caption_fid=1


coco30k_prompts=0
if [ "$coco30k_prompts" -eq 1 ]; then
    jsonl_filepath="" # 测试coco FID的话将其置为空 coco30k_prompts=1
    gt_path=/home/shaoyuantian/.cache/T2IBenchmark/MS-COCO_val2014_fid_stats.npz
elif [ "$imagenet_size" -eq 256 ]; then
    jsonl_filepath="/home/shaoyuantian/program/QInfinity/data/imagenet_val.jsonl"
    gt_path=/home/shaoyuantian/program/QInfinity/data/imagenet_fid_stats/VIRTUAL_imagenet256_labeled.npz
elif [ "$imagenet_size" -eq 512 ]; then
    jsonl_filepath="/home/shaoyuantian/program/QInfinity/data/imagenet_val.jsonl"
    gt_path=/home/shaoyuantian/program/QInfinity/data/imagenet_fid_stats/VIRTUAL_imagenet512.npz
else
    gt_path=${out_dir}/gt
fi

out_dir=${out_dir_root}/val_long_caption_fid_${sub_fix}

test_fid
