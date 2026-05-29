import json
import math
from pathlib import Path

# ===== 修改这里即可 =====
train_json = Path("/home/mi2488/hot/projects/ViPET-ReportGen/VLMs/data_example/stage2_real_reports/stage2_train_single_turn.json")

num_gpus = 2
per_device_train_batch_size = 16
gradient_accumulation_steps = 8
num_train_epochs = 20
warmup_ratio = 0.03
# =======================

num_train_samples = len(json.load(open(train_json, encoding="utf-8")))

micro_batch_global = num_gpus * per_device_train_batch_size
effective_batch_size = micro_batch_global * gradient_accumulation_steps

# Dataloader micro-batches per epoch
mini_batches_per_epoch = math.ceil(num_train_samples / micro_batch_global)

# HuggingFace Trainer实际使用 floor：len(dataloader) // gradient_accumulation_steps
optimizer_steps_per_epoch_floor = mini_batches_per_epoch // gradient_accumulation_steps

# 仅作为参考：数学上如果不丢最后不完整 accumulation，会是 ceil
optimizer_steps_per_epoch_ceil = math.ceil(mini_batches_per_epoch / gradient_accumulation_steps)

total_optimizer_steps = optimizer_steps_per_epoch_floor * num_train_epochs
warmup_steps = math.ceil(total_optimizer_steps * warmup_ratio)

samples_used_per_epoch = optimizer_steps_per_epoch_floor * effective_batch_size
approx_samples_dropped_per_epoch = max(0, num_train_samples - samples_used_per_epoch)

print("===== Stage 2 step calculation, matching HuggingFace Trainer =====")
print("train_json:", train_json)
print("num_train_samples:", num_train_samples)
print("num_gpus:", num_gpus)
print("per_device_train_batch_size:", per_device_train_batch_size)
print("gradient_accumulation_steps:", gradient_accumulation_steps)
print("num_train_epochs:", num_train_epochs)
print()

print("micro_batch_global = num_gpus * per_device_train_batch_size")
print("micro_batch_global:", micro_batch_global)
print()

print("effective_batch_size = micro_batch_global * gradient_accumulation_steps")
print("effective_batch_size:", effective_batch_size)
print()

print("mini_batches_per_epoch = ceil(num_train_samples / micro_batch_global)")
print("mini_batches_per_epoch:", mini_batches_per_epoch)
print()

print("optimizer_steps_per_epoch = mini_batches_per_epoch // gradient_accumulation_steps")
print("optimizer_steps_per_epoch:", optimizer_steps_per_epoch_floor)
print()

print("ceil version for reference:", optimizer_steps_per_epoch_ceil)
print()

print("total_optimizer_steps = optimizer_steps_per_epoch * num_train_epochs")
print("total_optimizer_steps:", total_optimizer_steps)
print()

print("warmup_steps = ceil(total_optimizer_steps * warmup_ratio)")
print("warmup_steps:", warmup_steps)
print()

print("approx_samples_used_per_epoch:", samples_used_per_epoch)
print("approx_samples_not_contributing_to_full_accumulation_per_epoch:", approx_samples_dropped_per_epoch)

print("\nExpected epoch-end checkpoints:")
for epoch in range(1, num_train_epochs + 1):
    print(f"epoch {epoch:02d}: checkpoint-{epoch * optimizer_steps_per_epoch_floor}")
