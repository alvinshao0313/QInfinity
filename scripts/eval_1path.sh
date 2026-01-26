
export CUDA_VISIBLE_DEVICES=4,5,6,7

MODEL_DIR="./token_avg_gptq/infinity_2b_W4gptq_G128Asy_20260105_112106"

for model_path in "$MODEL_DIR"/*.pth; do
    echo "Evaluating model: $model_path"
    # bash evaluation/image_reward/img_reward_ddp_1path.sh "$model_path"
    # bash evaluation/hpsv2/hpsv2_ddp_1path.sh "$model_path"
    # bash evaluation/gen_eval/gen_eval_ddp_1path.sh "$model_path"
    # bash evaluation/dpg_bench/dpg_infer4eval_1path.sh "$model_path"
    # bash evaluation/fid/mjhq_fid_test_ddp_1path_landscape.sh "$model_path"
    bash evaluation/fid/mjhq_fid_test_ddp_1path_people.sh "$model_path"
    # bash evaluation/fid/mjhq_fid_test_ddp_1path_food.sh "$model_path"
done
