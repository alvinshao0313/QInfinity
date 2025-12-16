import json
import os
import sys
import argparse
import torch.distributed as tdist
from tqdm import tqdm
import math
import numpy as np
import cv2
import torch
import traceback
import shutil
import hashlib

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from tools.run_infinity import *
from infinity.models.pipeline import InfinityPipeline
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates


def process_short_text(short_text):
    if '--' in short_text:
        processed_text = short_text.split('--')[0]
        if processed_text:
            short_text = processed_text
    return short_text


def get_prompt_id(prompt):
    md5 = hashlib.md5()
    md5.update(prompt.encode('utf-8'))
    prompt_id = md5.hexdigest()
    return prompt_id


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--rewrite_prompt', type=int, default=0, choices=[0, 1])
    parser.add_argument('--out_dir', type=str, default='')
    parser.add_argument('--coco30k_prompts', type=int, default=0, choices=[0, 1])
    parser.add_argument('--save4fid_eval', type=int, default=0, choices=[0, 1])
    parser.add_argument('--save_recons_img', type=int, default=0, choices=[0, 1])
    parser.add_argument('--jsonl_filepath', type=str, default='')
    parser.add_argument('--long_caption_fid', type=int, default=1, choices=[0, 1])
    parser.add_argument('--fid_max_examples', type=int, default=-1)
    parser.add_argument('--n_samples', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for inference')
    args = parser.parse_args()

    # Initialize DDP
    tdist.init_process_group(backend='nccl')
    rank = tdist.get_rank()
    world_size = tdist.get_world_size()
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    args.cfg = list(map(float, args.cfg.split(',')))
    if len(args.cfg) == 1:
        args.cfg = args.cfg[0]

    np.random.seed(0)

    if args.coco30k_prompts:
        from T2IBenchmark.datasets import get_coco_30k_captions
        id2caption = get_coco_30k_captions()
        captions = []
        ids = []
        lines4infer = []
        for d in id2caption.items():
            ids.append(d[0])
            captions.append(d[1])
        np.random.seed(0)
        np.random.shuffle(captions)
        lines4infer = [{'prompt': prompt, 'h_div_w': 1.0, 'infer_type': 'infer/coco30k_prompt'} for prompt in captions]

    if args.jsonl_filepath:
        lines4infer = []
        with open(args.jsonl_filepath, 'r') as f:
            for line in f:
                meta = json.loads(line)
                gt_image_path = meta['image_path']
                if args.long_caption_fid:
                    prompt = meta['long_caption']
                else:
                    prompt = meta['text']
                if not prompt:
                    continue
                lines4infer.append({
                    'prompt': prompt,
                    'h_div_w': meta['h_div_w'],
                    'infer_type': 'val/laion_coco_long_caption',
                    'gt_image_path': gt_image_path,
                    'meta_line': line,
                })

    if args.fid_max_examples > 0:
        lines4infer = lines4infer[:args.fid_max_examples]

    if rank == 0:
        print(f'Totally {len(lines4infer)} items for infer')

    if args.out_dir:
        out_dir = args.out_dir
    else:
        out_dir = osp.join('output', osp.basename(osp.dirname(args.model_path)), osp.splitext(
            osp.basename(args.model_path))[0], f'coco30k_infer' if args.coco30k_prompts else 'comprehensive_infer')

    if rank == 0:
        print(f'save to {out_dir}')
        os.makedirs(out_dir, exist_ok=True)

        json_path = os.path.join(out_dir, 'args.json')
        with open(json_path, 'w') as f:
            json.dump(vars(args), f, indent=4)
        print(f"Saved args to: {json_path}")

    # Distribute data
    total_samples = len(lines4infer)
    per_gpu = (total_samples + world_size - 1) // world_size
    start_idx = rank * per_gpu
    end_idx = min(start_idx + per_gpu, total_samples)
    my_lines4infer = lines4infer[start_idx:end_idx]
    print(f"[Rank {rank}] Processing {len(my_lines4infer)} samples (indices {start_idx} to {end_idx})")

    # Load models
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)

    # Initialize Pipeline
    pipe = InfinityPipeline(
        infinity_model=infinity,
        vae=vae,
        text_tokenizer=text_tokenizer,
        text_encoder=text_encoder,
        device=device,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32
    )

    # Group by h_div_w
    from collections import defaultdict
    groups = defaultdict(list)
    for item in my_lines4infer:
        # Snap h_div_w to template
        h_div_w = item['h_div_w']
        h_div_w_template = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h_div_w))]
        groups[h_div_w_template].append(item)

    jsonl_list = []

    # Process each group
    for h_div_w, group_items in groups.items():
        # Batch processing
        num_batches = (len(group_items) + args.batch_size - 1) // args.batch_size

        iterator = tqdm(range(num_batches), desc=f"Rank {rank} (AR={h_div_w:.2f})", position=rank)

        for batch_idx in iterator:
            batch_start = batch_idx * args.batch_size
            batch_end = min(batch_start + args.batch_size, len(group_items))
            batch_items = group_items[batch_start:batch_end]

            # Filter out already existing images
            prompts_to_gen = []
            indices_to_gen = []

            for i, item in enumerate(batch_items):
                prompt = process_short_text(item['prompt'])
                prompt_id = get_prompt_id(prompt)
                save_file = osp.join(out_dir, 'pred', f'{prompt_id}.jpg')

                if osp.exists(save_file):
                    # Already exists, just add to jsonl
                    item['image_path'] = osp.abspath(save_file)
                    jsonl_list.append(json.dumps(item) + '\n')
                else:
                    prompts_to_gen.append(prompt)
                    indices_to_gen.append(i)

            if not prompts_to_gen:
                # Flush jsonl periodically
                if len(jsonl_list) > 0:
                    jsonl_file = osp.join(out_dir, f'meta_info_rank{rank}.jsonl')
                    with open(jsonl_file, 'a') as f:  # Append mode
                        f.writelines(jsonl_list)
                    jsonl_list = []
                continue

            try:
                # Generate batch
                # Note: InfinityPipeline returns list of images (numpy arrays in BGR/RGB? Pipeline returns RGB tensor converted to numpy uint8)
                # Pipeline returns: img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,)) -> BGR for cv2?
                # flip(dims=(3,)) on RGB (from permute) makes it BGR.

                images = pipe(
                    prompt=prompts_to_gen,
                    cfg_scale=args.cfg if isinstance(args.cfg, (int, float)) else args.cfg[0],  # Handle list cfg
                    tau=args.tau if isinstance(args.tau, (int, float)) else args.tau[0],
                    top_k=900,
                    top_p=0.97,
                    h_div_w=h_div_w,
                    pn=args.pn,
                    seed=args.seed
                )

                # Save images and update metadata
                for idx, img_tensor in zip(indices_to_gen, images):
                    item = batch_items[idx]
                    prompt = process_short_text(item['prompt'])
                    prompt_id = get_prompt_id(prompt)
                    save_file = osp.join(out_dir, 'pred', f'{prompt_id}.jpg')

                    os.makedirs(osp.dirname(save_file), exist_ok=True)
                    # img_tensor is already on GPU or CPU? Pipeline returns tensor.
                    # Pipeline: return img (tensor)

                    img_np = img_tensor.cpu().numpy()
                    cv2.imwrite(save_file, img_np)

                    item['image_path'] = osp.abspath(save_file)
                    jsonl_list.append(json.dumps(item) + '\n')

                # Flush jsonl
                if len(jsonl_list) > 0:
                    jsonl_file = osp.join(out_dir, f'meta_info_rank{rank}.jsonl')
                    with open(jsonl_file, 'a') as f:
                        f.writelines(jsonl_list)
                    jsonl_list = []

            except Exception as e:
                print(f"[Rank {rank}] Error in batch: {e}", traceback.print_exc())

    tdist.barrier()

    if rank == 0:
        print("Merging JSONL files...")
        final_jsonl_file = osp.join(out_dir, 'meta_info.jsonl')
        # Clear existing file if any
        if os.path.exists(final_jsonl_file):
            os.remove(final_jsonl_file)

        with open(final_jsonl_file, 'w') as outfile:
            for r in range(world_size):
                rank_file = osp.join(out_dir, f'meta_info_rank{r}.jsonl')
                if os.path.exists(rank_file):
                    with open(rank_file, 'r') as infile:
                        outfile.write(infile.read())
        print(f"Merged metadata saved to {final_jsonl_file}")

    tdist.destroy_process_group()
