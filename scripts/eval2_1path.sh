
export CUDA_VISIBLE_DEVICES=0,1,2,3

MODEL_DIR="/home/shaoyuantian/program/QInfinity/int4_model"

for model_path in "$MODEL_DIR"/*/*.pth; do
    echo "Evaluating model: $model_path"
    # bash evaluation/image_reward/img_reward_ddp_1path.sh "$model_path"
    # bash evaluation/hpsv2/hpsv2_ddp_1path.sh "$model_path"
    # bash evaluation/gen_eval/gen_eval_ddp_1path.sh "$model_path"
    # bash evaluation/dpg_bench/dpg_infer4eval_1path.sh "$model_path"
    # bash evaluation/fid/mjhq_fid_test_ddp_1path.sh "$model_path"
    bash evaluation/low_level/low_level.sh "$model_path"
done
