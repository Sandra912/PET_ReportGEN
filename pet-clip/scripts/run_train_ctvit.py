# from transformers import BertTokenizer, BertModel
from transformers import AutoTokenizer, AutoModel
from ct_clip import CTCLIP, TextTransformer 
from CTCLIPTrainer import CTClipTrainer
from log import Logger

# pretrain = 'microsoft/BiomedVLP-CXR-BERT-specialized'

# text_encoder = BertModel.from_pretrained(pretrain)

# Vietnamese PhoBERT: 文本输入 report --> tokenizer 分词 --> PhoBERT 编码成 text embedding
# pretrain = 'vinai/phobert-base'
# tokenizer = BertTokenizer.from_pretrained(pretrain, do_lower_case=True)
# text_encoder = BertModel.from_pretrained(pretrain)

pretrain = 'microsoft/BiomedVLP-CXR-BERT-specialized'
tokenizer = AutoTokenizer.from_pretrained(pretrain, trust_remote_code=True)
text_encoder = AutoModel.from_pretrained(pretrain, trust_remote_code=True)

from ctvit import CTViT

# 3D Vision Transformer
# 3D volume, 切成很多 patch / tubelet, 每个 patch 变成一个 token, Transformer 建模这些 token 之间的关系, 输出 image embedding
image_encoder = CTViT(
    dim = 512, # 每个小 patch 被编码成一个 512 维向量
    codebook_size = 8192,
    image_size = 480, # 每张 PET/CT slice: 480 x 480
    patch_size = 20, # 把每张 480×480 的 slice 切成 20×20 的小块
    temporal_patch_size = 10, # 表示沿着 depth/slice 方向，每 10 张 slice 作为一个 temporal patch group
    spatial_depth = 4, # 一张 2D slice 内部的 H × W 平面关系, 同一 slice 内部空间关系建模”的 Transformer block 重复做 4 次
    temporal_depth = 4, # slice/depth 方向, 跨 slice / 深度方向关系建模”的 Transformer block 重复做 4 次
    dim_head = 32,
    heads = 8
)
#dim_image = 131072,

# CTCLIP = CTViT image encoder + BiomedVLP text encoder
# CLIP 目标：正确配对的 image-report embedding 相似度高， 错误配对的 image-report embedding 相似度低
# image → CTViT → 294912 dim → projection → 512 dim
# text  → BERT  → 768 dim    → projection → 512 dim

clip = CTCLIP(
    image_encoder = image_encoder,
    text_encoder = text_encoder,
    dim_text = 768,
    dim_image = 294912, # CTViT 输出的图像特征被 flatten 后的维度是 294912
    dim_latent = 512, # image embedding 和 text embedding 都会被投影到 512 维 latent space，然后在这个空间里做相似度对比
    extra_latent_projection = False, # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
    use_mlm=False,
    downsample_image_embeds = False,
    use_all_token_embeds = False
)

# save ckpt of CT-CLIP
import torch
from collections import OrderedDict

checkpoint_path = 'pretrained/ctvit_pretrained.pt'
state_dict = torch.load(checkpoint_path)

new_state_dict = OrderedDict()
for k, v in state_dict.items():
    new_key = k.replace("module.", "")
    new_state_dict[new_key] = v

# missing, unexpected = clip.visual_transformer.load_state_dict(new_state_dict, strict=False)
# print('[CT-ViT load] missing keys:', len(missing))
# print('[CT-ViT load] unexpected keys:', len(unexpected))
# print('[CT-ViT load] first unexpected:', unexpected[:10])

# 修改为 shape-filtered loading 
# shape-filtered loading: only load weights whose names and shapes match
visual_sd = clip.visual_transformer.state_dict()

filtered_state_dict = OrderedDict()
skipped = []

for k, v in new_state_dict.items():
    if k in visual_sd and tuple(v.shape) == tuple(visual_sd[k].shape):
        filtered_state_dict[k] = v
    else:
        skipped.append(k)

missing, unexpected = clip.visual_transformer.load_state_dict(filtered_state_dict, strict=False)

print('[CT-ViT load] loaded keys:', len(filtered_state_dict))
print('[CT-ViT load] skipped keys:', len(skipped))
print('[CT-ViT load] first skipped:', skipped[:20])
print('[CT-ViT load] missing keys:', len(missing))
print('[CT-ViT load] unexpected keys:', len(unexpected))


# experiment_name = "CTVit_CLIP_BiomedVLP_en"
experiment_name = "CTVit_CLIP_BiomedVLP_en_earlystop"
logger = Logger(project="ViPET-ReportGen", experiment_name=experiment_name)

trainer = CTClipTrainer(
    clip,
    root='/home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split',
    comparation_path=None, # path to comparation data if you want to use comparation data else None
    batch_size = 8,
    tokenizer=tokenizer, # 把 report 文本转成 token ids
    results_folder=f"results/{experiment_name}", # path to save results
    num_train_steps = 10**9,
    save_model_every = 0, # 100001
    num_workers = 32, # 8
    logger=logger,
)

trainer.train()
