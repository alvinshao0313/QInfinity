
export CUDA_VISIBLE_DEVICES=0,1,2,3

MODEL_DIR="./rtn_ft_all"

for model_path in "$MODEL_DIR"/*/*.pth; do
    echo "Evaluating model: $model_path"
    bash evaluation/image_reward/img_reward_ddp_q_path.sh "$model_path"
    bash evaluation/hpsv2/hpsv2_ddp_q_path.sh "$model_path"
    bash evaluation/gen_eval/gen_eval_ddp_q_path.sh "$model_path"
    bash evaluation/dpg_bench/dpg_infer4eval_q_path.sh "$model_path"
    bash evaluation/fid/mjhq_fid_test_ddp_q_path_landscape.sh "$model_path"
    bash evaluation/fid/mjhq_fid_test_ddp_q_path_people.sh "$model_path"
    bash evaluation/fid/mjhq_fid_test_ddp_q_path_food.sh "$model_path"
done
