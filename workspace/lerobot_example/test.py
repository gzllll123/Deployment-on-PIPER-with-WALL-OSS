import torch

# 查看可用 GPU 数量
print(f"可用 GPU 数量: {torch.cuda.device_count()}")

# 查看当前程序默认使用的 GPU 编号
print(f"当前 GPU 编号: {torch.cuda.current_device()}")

# 查看特定编号 GPU 的名称
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")