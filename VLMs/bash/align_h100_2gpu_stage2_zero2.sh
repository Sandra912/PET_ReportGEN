#!/bin/bash
set -e

export PYTHONPATH=/home/mi2488/hot/projects/ViPET-ReportGen/VLMs:/home/mi2488/hot/projects/ViPET-ReportGen/VLMs/llava/train:/home/mi2488/hot/projects/ViPET-ReportGen/VLMs/llava/model/multimodal_encoder:$PYTHONPATH

deepspeed --num_gpus=2 llava/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path /home/mi2488/hot/models/llava-med-v1.5-mistral-7b \
    --version v1 \
    --data_path /home/mi2488/hot/projects/ViPET-ReportGen/VLMs/data_example/stage2_real_reports/stage2_train_single_turn.json \
    --eval_data_path /home/mi2488/hot/projects/ViPET-ReportGen/VLMs/data_example/stage2_real_reports/stage2_val_single_turn.json \
    --image_folder /home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split \
    --vision_tower /home/mi2488/hot/projects/ViPET-ReportGen/pet-clip/results/CTVit_CLIP_BiomedVLP_en_earlystop/ctvit_stage1_vision_encoder_stage2_strict.pt \
    --tune_mm_mlp_adapter True \
    --mm_projector_type linear \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --bf16 True \
    --output_dir /home/mi2488/hot/projects/ViPET-ReportGen/VLMs/outputs/stage2_align_ctvit_mistral_real_reports_2h100_zero2 \
    --logging_dir /home/mi2488/hot/projects/ViPET-ReportGen/VLMs/outputs/stage2_align_ctvit_mistral_real_reports_2h100_zero2/tensorboard \
    --num_train_epochs 20 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 8 \
    --eval_strategy "epoch" \
    --save_strategy "epoch" \
    --load_best_model_at_end True \
    --metric_for_best_model eval_loss \
    --greater_is_better False \
    --optim adamw_torch \
    --learning_rate 2e-3 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --lazy_preprocess True \
    --report_to tensorboard