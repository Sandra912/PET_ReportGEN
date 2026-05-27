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

image_encoder = CTViT(
    dim = 512,
    codebook_size = 8192,
    image_size = 480,
    patch_size = 20,
    temporal_patch_size = 10,
    spatial_depth = 4,
    temporal_depth = 4,
    dim_head = 32,
    heads = 8
)
#dim_image = 131072,

#CTCLIP = CTViT image encoder + PhoBERT text encoder
clip = CTCLIP(
    image_encoder = image_encoder,
    text_encoder = text_encoder,
    dim_text = 768,
    dim_image = 294912,
    dim_latent = 512,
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


experiment_name = "CTVit_CLIP_BiomedVLP_en"
logger = Logger(project="ViPET-ReportGen", experiment_name=experiment_name)

trainer = CTClipTrainer(
    clip,
    root='/home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split',
    comparation_path=None, # path to comparation data if you want to use comparation data else None
    batch_size = 8,
    tokenizer=tokenizer,
    results_folder=f"results/{experiment_name}", # path to save results
    num_train_steps = 2001, # 100001
    num_workers = 32, # 8
    logger=logger,
)

trainer.train()
