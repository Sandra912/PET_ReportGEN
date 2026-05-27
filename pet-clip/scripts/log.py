import os
from typing import Any, Dict, Optional

import torch
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """
    TensorBoard logger replacement for the original W&B logger.

    Original project usage:
        logger = Logger(project=..., experiment_name=...)
        logger.log(key, value)
        logger.log_loss(loss)
        logger.log_img(key, img_tensor)
        logger.log_to_tensorboard()

    This version keeps the same interface as much as possible, but writes to TensorBoard.
    """

    def __init__(
        self,
        project: str = "ViPET-ReportGen",
        experiment_name: str = "default",
        log_dir: Optional[str] = None,
    ):
        self.project = project
        self.experiment_name = experiment_name

        if log_dir is None:
            log_dir = os.path.join("runs", project, experiment_name)

        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir=self.log_dir)
        self.logs_dict: Dict[str, Any] = {}
        self.global_step = 0

        print(f"[TensorBoard] Logging to: {self.log_dir}")

    def log(self, key: str, value: Any):
        """
        Store a metric in memory. It will be flushed to TensorBoard by log_to_tensorboard().
        """
        self.logs_dict[key] = value

    def log_loss(self, loss: Any, section: str = "train"):
        """
        Log loss immediately.
        """
        loss_value = self._to_scalar(loss)
        if loss_value is not None:
            self.writer.add_scalar(f"{section}/loss", loss_value, self.global_step)
            self.writer.flush()

    def log_img(self, key: str, img_tensor: Any, section: str = "train"):
        """
        Log image-like tensors to TensorBoard.

        Supports common shapes:
        - [H, W]
        - [C, H, W]
        - [B, C, H, W]
        - [B, C, D, H, W] or [C, D, H, W], using middle slice
        """
        try:
            img = self._prepare_image(img_tensor)
            if img is None:
                print(f"[TensorBoard] Skip image {section}/{key}: unsupported shape")
                return

            if img.ndim == 2:
                self.writer.add_image(f"{section}/{key}", img, self.global_step, dataformats="HW")
            elif img.ndim == 3:
                self.writer.add_image(f"{section}/{key}", img, self.global_step, dataformats="CHW")
            else:
                print(f"[TensorBoard] Skip image {section}/{key}: final shape={tuple(img.shape)}")
                return

            self.writer.flush()

        except Exception as e:
            print(f"[TensorBoard] Skip image {section}/{key}: {e}")

    def log_to_tensorboard(self, section: str = "train"):
        """
        Flush stored metrics to TensorBoard.
        """
        step = self._infer_step()

        for key, value in self.logs_dict.items():
            scalar = self._to_scalar(value)

            if scalar is not None:
                self.writer.add_scalar(f"{section}/{key}", scalar, step)
            else:
                # Avoid crashing training because of non-scalar logs.
                pass

        self.writer.flush()
        self.global_step = step + 1

    def finish(self):
        self.writer.flush()
        self.writer.close()

    def close(self):
        self.finish()

    def _infer_step(self) -> int:
        """
        Prefer explicit 'steps' or 'step' from logs_dict; otherwise use internal global_step.
        """
        for key in ("steps", "step", "global_step", "train/steps"):
            if key in self.logs_dict:
                try:
                    value = self.logs_dict[key]
                    if hasattr(value, "item"):
                        value = value.item()
                    return int(value)
                except Exception:
                    pass

        return int(self.global_step)

    @staticmethod
    def _to_scalar(value: Any) -> Optional[float]:
        """
        Convert common numeric/tensor values to scalar.
        """
        try:
            if isinstance(value, bool):
                return float(value)

            if isinstance(value, (int, float)):
                return float(value)

            if hasattr(value, "detach"):
                value = value.detach()

            if hasattr(value, "cpu"):
                value = value.cpu()

            if hasattr(value, "item"):
                return float(value.item())

            return None

        except Exception:
            return None

    @staticmethod
    def _prepare_image(img_tensor: Any):
        """
        Convert tensor/array to image for TensorBoard.
        """
        if isinstance(img_tensor, torch.Tensor):
            img = img_tensor.detach().cpu()
        else:
            try:
                img = torch.as_tensor(img_tensor)
            except Exception:
                return None

        img = img.float()

        # Remove trivial dimensions
        while img.ndim > 0 and img.shape[0] == 1 and img.ndim > 3:
            img = img[0]

        # [B, C, D, H, W] -> first batch -> [C, D, H, W]
        if img.ndim == 5:
            img = img[0]

        # [C, D, H, W] -> choose middle D slice -> [C, H, W]
        if img.ndim == 4:
            c, d, h, w = img.shape
            mid = d // 2
            img = img[:, mid, :, :]

        # [C, H, W] is okay. If C > 3, take first channel.
        if img.ndim == 3:
            if img.shape[0] > 3:
                img = img[:1]

        # Normalize for visualization only
        try:
            min_v = img.min()
            max_v = img.max()
            if (max_v - min_v) > 1e-8:
                img = (img - min_v) / (max_v - min_v)
        except Exception:
            pass

        return img
