import os
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import random
import torch
import cv2
import numpy as np
import argparse
from tools.run_infinity import *
import gc
import json
from cleanfid import fid
from tqdm import tqdm
import torch.distributed as dist
import clip
from PIL import Image

mjhq30k_json_path = '/home/shaoyuantian/.cache/huggingface/hub/datasets--playgroundai--MJHQ-30K/snapshots/15b0a659e066e763d0e9a6cd8f00e25f8af5e084/meta_data.json'

# ================= DDP 初始化 =================


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        print("Not using DDP, falling back to CPU or single GPU")
        rank = 0
        world_size = 1
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device


def compute_clip_score_local(image_path, text, model, preprocess, device):
    try:
        image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)
        text_token = clip.tokenize([text], truncate=True).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(text_token)

        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        similarity = (image_features @ text_features.T).item()
        return similarity
    except Exception as e:
        print(f"Error computing clip score for {image_path}: {e}")
        return 0.0


def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--out_dir', type=str, default='')
    parser.add_argument('--gt_path', type=str, default='')
    parser.add_argument('--category', type=str, default='people')
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_ddp()
    # ================= 模型加载 =================
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    text_encoder = text_encoder.to(device)

    vae = load_visual_tokenizer(args)
    vae = vae.to(device)

    infinity = load_transformer(vae, args)
    infinity = infinity.to(device)

    # 16GB memo settings
    args.cfg = list(map(float, args.cfg.split(',')))
    if len(args.cfg) == 1:
        args.cfg = args.cfg[0]
    h_div_w = 1 / 1
    enable_positive_prompt = 0

    h_div_w_template_ = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h_div_w))]
    scale_schedule = dynamic_resolution_h_w[h_div_w_template_][args.pn]['scales']
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    # ================= 数据准备 =================
    with open(mjhq30k_json_path) as f:
        meta_data = json.load(f)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)

        # Save args to JSON in output directory
        json_path = os.path.join(args.out_dir, 'args.json')
        with open(json_path, 'w') as f:
            json.dump(vars(args), f, indent=4)
        print(f"Saved args to: {json_path}")

    # 确保目录创建完成再继续
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])

    data_items = []
    for img_id, data in meta_data.items():
        if args.category in data['category']:
            data_items.append((img_id, data))

    # 数据分片
    my_data_items = data_items[rank::world_size]

    if rank == 0:
        print(f"Total items: {len(data_items)}, processing {len(my_data_items)} items per rank (approx).")

    # ================= 图像生成循环 =================
    for img_id, data in tqdm(my_data_items, disable=(rank != 0), desc=f"Rank {rank} Gen"):
        prompt = data['prompt']
        category = data['category']

        # 检查图片是否已存在，跳过已生成的（断点续传）
        save_cat_dir = os.path.join(args.out_dir, category)
        save_path = os.path.join(save_cat_dir, f"{img_id}.png")

        if os.path.exists(save_path):
            continue

        # 创建子目录 (为了安全，最好在这里做个 exist_ok=True)
        os.makedirs(save_cat_dir, exist_ok=True)

        with torch.inference_mode():
            generated_image = gen_one_img(
                infinity,
                vae,
                text_tokenizer,
                text_encoder,
                prompt,
                g_seed=args.seed,
                gt_leak=0,
                gt_ls_Bl=None,
                cfg_list=args.cfg,
                tau_list=args.tau,
                scale_schedule=scale_schedule,
                cfg_insertion_layer=[args.cfg_insertion_layer],
                vae_type=args.vae_type,
                sampling_per_bits=args.sampling_per_bits,
                enable_positive_prompt=enable_positive_prompt,
            )

            cv2.imwrite(save_path, generated_image.cpu().numpy())

    # 等待所有卡生成完毕，显式指定 device_ids 消除警告
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])

    if rank == 0:
        print("Generation finished on all ranks.")

    # 清理显存
    del infinity, vae, text_encoder
    torch.cuda.empty_cache()
    results = {"category": args.category, }

    # ================= 评估: FID (仅 Rank 0) =================
    if rank == 0:
        print("Computing FID score...")
        ref_dir = os.path.join(args.gt_path, args.category)
        gen_dir = save_cat_dir

        try:
            # 这一步会自动下载 InceptionV3，如果之前删除了缓存，这里会重新下载
            fid_score = fid.compute_fid(ref_dir, gen_dir, use_dataparallel=False)
            print(f'FID score: {fid_score}')
            results['FID'] = fid_score

        except Exception as e:
            print(f"FID computation failed: {e}")
            print("Tip: If you see a zip archive error, run: rm -rf ~/.cache/cleanfid/")

    # ================= 评估: CLIP Score (并行计算) =================
    # 重新加载 CLIP 模型
    # 加载 CLIP 到当前设备
    clip_model, clip_preprocess = clip.load("ViT-L/14", device=device)

    # 每个 rank 计算自己刚才生成的那部分图片的 CLIP score
    # 这样避免了读取文件列表的麻烦，直接复用 my_data_items
    local_score_sum = 0.0
    local_count = 0

    print(f"Rank {rank} computing CLIP scores...")
    for img_id, data in tqdm(my_data_items, disable=(rank != 0), desc=f"Rank {rank} CLIP"):
        category = data['category']
        prompt = data['prompt']
        image_path = os.path.join(args.out_dir, category, f"{img_id}.png")

        if os.path.exists(image_path):
            s = compute_clip_score_local(image_path, prompt, clip_model, clip_preprocess, device)
            local_score_sum += s
            local_count += 1

    # 汇总所有 rank 的结果
    global_score_sum = torch.tensor([local_score_sum], dtype=torch.float64, device=device)
    global_count = torch.tensor([local_count], dtype=torch.float64, device=device)

    dist.all_reduce(global_score_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_count, op=dist.ReduceOp.SUM)

    if rank == 0:
        total_count = int(global_count.item())
        if total_count > 0:
            avg_score = global_score_sum.item() / total_count
            print(f"Total images processed: {total_count}")
            print(f"Average CLIP Score: {avg_score * 100:.4f}")
            results['CLIP Score'] = avg_score * 100
        else:
            print("No images were processed for CLIP score.")

    if rank == 0:
        # 保存结果到 JSON 文件
        results_path = os.path.join(args.out_dir, "evaluation_results.json")
        with open(results_path, 'a') as f:
            json.dump(results, f, indent=4)
        print(f"Saved evaluation results to {results_path}")

    # 销毁进程组
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
    # 清理所有内存
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
