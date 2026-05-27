from transformers import BertTokenizer, BertModel
from ct_clip import CTCLIP
from CTCLIPTrainer import CTClipTrainer
from log import Logger

from ctvit import CTViT

import os
import torch
from collections import OrderedDict


# =========================
# Local smoke-test settings
# 英文 BERT、你的数据路径、无 comparison data、无 checkpoint、20 steps
# =========================

DATA_ROOT = "/home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split"

# 你现在用的是英文 reports_en，所以先用英文 BERT 跑通。
# 如果服务器不能下载 bert-base-uncased，再改回 vinai/phobert-base 也能跑，但语义上不适合英文。
pretrain = "bert-base-uncased"

experiment_name = "CTVit_CLIP_en_smoke"

batch_size = 1
num_train_steps = 20
num_workers = 4

# 可选：如果以后你找到真正的 pretrained CTCLIP checkpoint，可以这样传：
# export CTCLIP_CKPT=/path/to/model.pth
checkpoint_path = os.environ.get("CTCLIP_CKPT", "")


print("[INFO] Loading tokenizer/text encoder:", pretrain)
tokenizer = BertTokenizer.from_pretrained(pretrain, do_lower_case=True)
text_encoder = BertModel.from_pretrained(pretrain)


image_encoder = CTViT(
    dim=512,
    codebook_size=8192,
    image_size=480,
    patch_size=20,
    temporal_patch_size=10,
    spatial_depth=4,
    temporal_depth=4,
    dim_head=32,
    heads=8,
)


clip = CTCLIP(
    image_encoder=image_encoder,
    text_encoder=text_encoder,
    dim_text=768,
    dim_image=294912,
    dim_latent=512,
    extra_latent_projection=False,
    use_mlm=False,
    downsample_image_embeds=False,
    use_all_token_embeds=False,
)


if checkpoint_path:
    print("[INFO] Loading checkpoint:", checkpoint_path)
    state_dict = torch.load(checkpoint_path, map_location="cpu")

    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_key = k.replace("module.", "")
        new_state_dict[new_key] = v

    missing, unexpected = clip.load_state_dict(new_state_dict, strict=False)
    print("[INFO] Missing keys:", len(missing))
    print("[INFO] Unexpected keys:", len(unexpected))
else:
    print("[WARN] No CTCLIP_CKPT provided. Smoke test will run without loading a pretrained CTCLIP checkpoint.")


logger = Logger(experiment_name=experiment_name)


trainer = CTClipTrainer(
    clip,
    root=DATA_ROOT,
    comparation_path=None,
    batch_size=batch_size,
    tokenizer=tokenizer,
    results_folder=f"results/{experiment_name}",
    num_train_steps=num_train_steps,
    num_workers=num_workers,
    logger=logger,
)


trainer.train()
