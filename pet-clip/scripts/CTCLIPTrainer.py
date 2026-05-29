from tqdm.auto import tqdm
"""
run_train_ctvit.py
    ↓
创建 CTCLIP 模型
    ↓
创建 CTClipTrainer
    ↓
trainer.train()
    ↓
反复执行 train_step()
    ↓
每一步：
    取一批 image + text
    tokenizer 处理 text
    CTCLIP 计算 image-text contrastive loss
    backward
    optimizer step
    TensorBoard log
    每 500 step 保存 CTClip.x.pt


mkdir -p logs
CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --num_processes 1 \
  --num_machines 1 \
  --mixed_precision no \
  --dynamo_backend no \
  scripts/run_train_ctvit.py 2>&1 | tee logs/ctvit_stage1_epoch_tb_$(date +%F_%H%M).log
"""

from pathlib import Path
from shutil import rmtree
from datetime import timedelta

from transformer_maskgit.optimizer import get_optimizer
from transformers import BertTokenizer, BertModel



import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler

from data_new import *

from einops import rearrange
import accelerate
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.utils import InitProcessGroupKwargs

import math
import torch.optim.lr_scheduler as lr_scheduler
from ct_clip import CTCLIP

# helpers
def apply_softmax(array):
    softmax = torch.nn.Softmax(dim=0)
    softmax_array = softmax(array)
    return softmax_array

def exists(val):
    return val is not None

def noop(*args, **kwargs):
    pass

# 把 DataLoader 变成一个无限循环的数据流
def cycle(dl):
    while True:
        for data in dl:
            yield data

def yes_or_no(question):
    answer = input(f'{question} (y/n) ')
    return answer.lower() in ('yes', 'y')

def accum_log(log, new_logs):
    for key, new_value in new_logs.items():
        old_value = log.get(key, 0.)
        log[key] = old_value + new_value
    return log

# 定义了一个 warmup + cosine annealing restart 的 learning rate scheduler
# 学习率从 0 慢慢升高, 之后按 cosine 曲线下降, 到周期末尾后 restart
class CosineAnnealingWarmUpRestarts(lr_scheduler._LRScheduler):
    def __init__(self, optimizer, T_0, T_mult=1, eta_max=0.1, T_warmup=10000, gamma=1.0, last_epoch=-1):
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_max = eta_max
        self.T_warmup = T_warmup
        self.gamma = gamma
        self.T_cur = 0
        self.lr_min = 0
        self.iteration = 0

        super(CosineAnnealingWarmUpRestarts, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.iteration < self.T_warmup:
            lr = self.eta_max * self.iteration / self.T_warmup
        else:
            self.T_cur = self.iteration - self.T_warmup
            T_i = self.T_0
            while self.T_cur >= T_i:
                self.T_cur -= T_i
                T_i *= self.T_mult
                self.lr_min = self.eta_max * (self.gamma ** self.T_cur)
            lr = self.lr_min + 0.5 * (self.eta_max - self.lr_min) * \
                 (1 + math.cos(math.pi * self.T_cur / T_i))

        self.iteration += 1
        return [lr for _ in self.optimizer.param_groups]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch
        self._update_lr()
        self._update_T()

    def _update_lr(self):
        self.optimizer.param_groups[0]['lr'] = self.get_lr()[0]

    def _update_T(self):
        if self.T_cur == self.T_0:
            self.T_cur = 0
            self.lr_min = 0
            self.iteration = 0
            self.T_0 *= self.T_mult
            self.eta_max *= self.gamma

class CTClipTrainer(nn.Module):
    def __init__(
        self,
        CTClip: CTCLIP,
        *,
        num_train_steps,
        batch_size,
        root = './',
        comparation_path='./',
        tokenizer = None,
        lr = 1.25e-6,
        logger,
        wd = 0.,
        max_grad_norm = 0.5,
        save_results_every = 500, # 1000
        save_model_every = 500 , # 1000
        results_folder = './',
        num_workers = 32, # 8
        accelerate_kwargs: dict = dict()
    ):
        super().__init__()
        # 创建 Accelerator
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=36000))
        self.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs, kwargs], **accelerate_kwargs)

        self.CTClip = CTClip
        if tokenizer != None:
            self.tokenizer=tokenizer
        else:
            self.tokenizer=BertTokenizer.from_pretrained('vinai/phobert-base',do_lower_case=True)

        self.register_buffer('steps', torch.Tensor([0]))

        self.num_train_steps = num_train_steps
        self.batch_size = batch_size
        
        # CTCLIP 里的所有参数都会被训练
        # 包括 CTViT image encoder，BiomedVLP text encoder， image projection， text projection， temperature
        all_parameters = set(CTClip.parameters())
        self.optim = get_optimizer(all_parameters, lr=lr, wd=wd)

        self.max_grad_norm = max_grad_norm
        self.lr=lr
        # Load the pre-trained weights
    
        self.ds = MedicalImageReportDataset(root=root, paraphase=True,
                                            comparation_path=comparation_path,
                                             augmentation=None, split='train')

        self.valid_ds = MedicalImageReportDataset(root=root,paraphase=False, augmentation=None, split='val')


        self.dl = DataLoader(
            self.ds,
            num_workers=num_workers,
            batch_size=self.batch_size,
            shuffle = True,
        )

        self.valid_dl = DataLoader(
            self.valid_ds,
            num_workers=num_workers,
            batch_size=1,
            shuffle = False,
        )

        # prepare with accelerator
        self.dl_iter=cycle(self.dl)
        self.valid_dl_iter=cycle(self.valid_dl)
        self.device = self.accelerator.device
        self.CTClip.to(self.device)

        (
 			self.dl_iter,
            self.valid_dl_iter,
            self.CTClip,
            self.optim,
        ) = self.accelerator.prepare(
            self.dl_iter,
            self.valid_dl_iter,
            self.CTClip,
            self.optim,
        )

        self.save_model_every = save_model_every
        self.save_results_every = save_results_every

        self.results_folder = Path(results_folder)

        # if len([*self.results_folder.glob('**/*')]) > 0 and yes_or_no('do you want to clear previous experiment checkpoints and results?'):
        #     rmtree(str(self.results_folder))

        self.results_folder.mkdir(parents=True, exist_ok=True)
        self.logger = logger



    def save(self, path):
        if not self.accelerator.is_local_main_process:
            return

        pkg = dict(
            model=self.accelerator.get_state_dict(self.CTClip),
            optim=self.optim.state_dict(),
        )
        torch.save(pkg, path)

    def load(self, path):
        path = Path(path)
        assert path.exists()
        pkg = torch.load(path)

        CTClip = self.accelerator.unwrap_model(self.CTClip)
        CTClip.load_state_dict(pkg['model'])

        self.optim.load_state_dict(pkg['optim'])

    def print(self, msg):
        self.accelerator.print(msg)


    @property
    def is_main(self):
        return self.accelerator.is_main_process

    def train_step(self):
        device = self.device

        steps = int(self.steps.item())

        self.CTClip.train()

        # logs
        logs = {}

        # update CTClip model
        video, text = next(self.dl_iter)
        device=self.device
        video=video.to(device)
        mask = torch.ones((video.shape[0], video.shape[2])).bool().to(device)
        #text = text.to(device)
        text = list(text)
        text_tokens=self.tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=258).to(device)

        #video = video
        with self.accelerator.autocast():
            loss = self.CTClip(text_tokens, video, return_loss=True, device=device)

        self.accelerator.backward(loss)
        accum_log(logs, {'loss': loss.item()})

        # 梯度裁剪： 如果梯度太大，就裁剪到max_grad_norm，防止训练不稳定
        if exists(self.max_grad_norm):
            self.accelerator.clip_grad_norm_(self.CTClip.parameters(), self.max_grad_norm)

        self.optim.step()
        self.optim.zero_grad()
        # self.print(f"{steps}: loss: {logs['loss']}")
        #  write logs to txt file 
        
        # with open(self.results_folder / '0_logs.txt', 'a') as f:
        #     f.write(f"{steps}: loss: {logs['loss']}\n")

        self.logger.log('loss', logs['loss'])
        self.logger.log('steps', steps)
        # log lr 
        self.logger.log('lr', self.optim.param_groups[0]['lr'])
        self.logger.log_to_tensorboard()

        if self.save_model_every and self.is_main and steps > 0 and not (steps % self.save_model_every):
            model_path = str(self.results_folder / f'CTClip.{steps}.pt')

            state_dict=self.accelerator.get_state_dict(self.CTClip, unwrap=False)
            self.accelerator.save(state_dict, model_path)

            self.print(f'{steps}: saving model to {str(self.results_folder)}')


        self.steps += 1
        return logs

    def train(self, log_fn=noop):
        device = next(self.CTClip.parameters()).device
        device = torch.device('cuda')

        # Lightweight Stage-1 early stopping experiment.
        # This keeps the original step-based training loop,
        # but converts 30 epochs to steps for reference and uses a smaller cap for quick testing.
        steps_per_epoch = len(self.dl)
        full_30epoch_steps = 30 * steps_per_epoch

        light_max_epochs = 30
        light_max_train_steps = light_max_epochs * steps_per_epoch
        check_every_steps = steps_per_epoch
        early_stop_warmup_checks = 2
        early_stop_patience = 3
        early_stop_min_delta_ratio = 1e-3

        max_train_steps = min(int(self.num_train_steps), light_max_train_steps)

        best_train_loss = float("inf")
        no_improve_checks = 0
        interval_loss_sum = 0.0
        interval_loss_count = 0
        check_id = 0

        self.print(
            f"[LightEarlyStop] train_samples={len(self.ds)}, "
            f"batch_size={self.batch_size}, "
            f"steps_per_epoch={steps_per_epoch}, "
            f"30_epochs_steps={full_30epoch_steps}, "
            f"light_max_epochs={light_max_epochs}, "
            f"light_max_train_steps={max_train_steps}, "
            f"check_every_steps={check_every_steps}, "
            f"patience={early_stop_patience}, "
            f"min_delta_ratio={early_stop_min_delta_ratio}"
        )

        pbar = None
        pbar_epoch_index = -1

        while int(self.steps.item()) < max_train_steps:
            logs = self.train_step()
            log_fn(logs)

            loss_value = float(logs["loss"])
            step_int = int(self.steps.item())

            # One tqdm progress bar per epoch
            epoch_index = min((step_int - 1) // steps_per_epoch, light_max_epochs - 1)
            step_in_epoch = ((step_int - 1) % steps_per_epoch) + 1

            if self.is_main and epoch_index != pbar_epoch_index:
                if pbar is not None:
                    pbar.close()
                pbar = tqdm(
                    total=steps_per_epoch,
                    desc=f"Epoch {epoch_index + 1}/{light_max_epochs}",
                    unit="step",
                    dynamic_ncols=True,
                    leave=True,
                    disable=not self.is_main,
                )
                pbar_epoch_index = epoch_index

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    loss=f"{loss_value:.4f}",
                    step=f"{step_in_epoch}/{steps_per_epoch}",
                    global_step=step_int,
                )
            interval_loss_sum += loss_value
            interval_loss_count += 1

            if step_int > 0 and step_int % check_every_steps == 0:
                check_id += 1
                avg_train_loss = interval_loss_sum / max(interval_loss_count, 1)
                approx_epoch = step_int / steps_per_epoch
                current_epoch = int(step_int // steps_per_epoch)

                # TensorBoard epoch-level metrics
                self.logger.log('epoch/avg_train_loss', avg_train_loss)
                self.logger.log('epoch/current_epoch', current_epoch)
                self.logger.log('epoch/global_step', step_int)

                # Save one checkpoint at the end of every epoch.
                if self.is_main:
                    epoch_path = str(self.results_folder / f"CTClip.epoch_{current_epoch:03d}.pt")
                    state_dict = self.accelerator.get_state_dict(self.CTClip, unwrap=False)
                    self.accelerator.save(state_dict, epoch_path)
                    self.print(f"[EpochSave] saved epoch checkpoint to {epoch_path}")

                if best_train_loss == float("inf"):
                    improved = True
                else:
                    min_improvement = best_train_loss * early_stop_min_delta_ratio
                    improved = avg_train_loss < (best_train_loss - min_improvement)

                if improved:
                    best_train_loss = avg_train_loss
                    no_improve_checks = 0

                    if self.is_main:
                        best_path = str(self.results_folder / "CTClip.light_earlystop_best.pt")
                        state_dict = self.accelerator.get_state_dict(self.CTClip, unwrap=False)
                        self.accelerator.save(state_dict, best_path)
                        self.print(f"[LightEarlyStop] saved best checkpoint to {best_path}")
                else:
                    if check_id >= early_stop_warmup_checks:
                        no_improve_checks += 1

                self.print(
                    f"[LightEarlyStop] step={step_int}/{max_train_steps}, "
                    f"approx_epoch={approx_epoch:.2f}, "
                    f"check={check_id}, "
                    f"avg_train_loss={avg_train_loss:.6f}, "
                    f"best_train_loss={best_train_loss:.6f}, "
                    f"no_improve_checks={no_improve_checks}/{early_stop_patience}"
                )

                interval_loss_sum = 0.0
                interval_loss_count = 0

                if (
                    check_id >= early_stop_warmup_checks
                    and no_improve_checks >= early_stop_patience
                ):
                    self.print(
                        f"[LightEarlyStop] triggered at step {step_int} "
                        f"(approx_epoch={approx_epoch:.2f}). "
                        f"Best train loss = {best_train_loss:.6f}"
                    )
                    break

        self.print('training complete')
