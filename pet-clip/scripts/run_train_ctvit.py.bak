

from transformers import BertTokenizer, BertModel
from ct_clip import CTCLIP, TextTransformer
from CTCLIPTrainer import CTClipTrainer
from log import Logger

# pretrain = 'microsoft/BiomedVLP-CXR-BERT-specialized'

# text_encoder = BertModel.from_pretrained(pretrain)

pretrain = 'vinai/phobert-base'
tokenizer = BertTokenizer.from_pretrained(pretrain, do_lower_case=True)
text_encoder = BertModel.from_pretrained(pretrain)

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

checkpoint_path = 'path_to_pretrained_model'
state_dict = torch.load(checkpoint_path)

new_state_dict = OrderedDict()
for k, v in state_dict.items():
    new_key = k.replace("module.", "")
    new_state_dict[new_key] = v

clip.load_state_dict(new_state_dict)

experiment_name = "CTVit_CLIP"
logger = Logger(experiment_name=experiment_name)

trainer = CTClipTrainer(
    clip,
    root='path_to_PET_report_paired_data',
    comparation_path='path_to_comparation_data', # path to comparation data if you want to use comparation data else None
    batch_size = 8,
    tokenizer=tokenizer,
    results_folder=f"results/{experiment_name}", # path to save results
    num_train_steps = 100001,
    num_workers = 8,
    logger=logger,
)

trainer.train()
