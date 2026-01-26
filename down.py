# from modelscope.pipelines import pipeline
# from modelscope.utils.constant import Tasks
# import modelscope
# import datasets
# print("modelscope:", modelscope.__version__)
# print("datasets:", datasets.__version__)
# model_id = 'iic/mplug_visual-question-answering_coco_large_en'
# pipeline_vqa = pipeline(Tasks.visual_question_answering, model=model_id)


import torch
# import torch.nn as nn
# import torch.nn.functional as F

# torch.manual_seed(0)

# # ----- config -----
# B, L = 2, 4
# embed_dim = 16
# num_heads = 4
# head_dim = embed_dim // num_heads

# # ----- 模拟你的模块参数 -----
# mat_qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)

# q_bias = nn.Parameter(torch.randn(embed_dim))
# v_bias = nn.Parameter(torch.randn(embed_dim))
# zero_k_bias = torch.zeros(embed_dim)

# # ----- 输入 -----
# x = torch.randn(B, L, embed_dim)

# # ====== 方法 A：F.linear ======
# bias_cat = torch.cat((q_bias, zero_k_bias, v_bias))  # (3D,)
# out_A = F.linear(x, mat_qkv.weight, bias=bias_cat)
# out_A = out_A.view(B, L, 3, num_heads, head_dim)

# # ====== 方法 B：Linear + 手动加 bias ======
# mat_qkv.bias = nn.Parameter(bias_cat)
# out_B = mat_qkv(x)
# out_B = out_B.view(B, L, 3, num_heads, head_dim)

# # ====== 对比 ======
# print("Max abs difference:", (out_A - out_B).abs().max().item())
# print("Allclose:", torch.allclose(out_A, out_B))

# 若完全一致（浮点误差下）会打印 True 和很小的误差
a = torch.load('/home/shaoyuantian/program/QInfinity/rtn_ft_all/infinity_2b_W4rtn_G128Asy_20260106_065140/infinity_2b_W4rtn_G128Asy_model.pth', weights_only=False)
print(a.keys())
