"""The B6/B7 image policies and the shared label policy (contract §4.2-§4.3, cards B6.2 and B7.2).

q(x, t, e) = sqrt(abar_t) x + sqrt(1 - abar_t) e is ``Schedule.add_noise``. Training:

  M_t = where(g, q(z0M, tM, eM), q(z_bg, tM, eM))                       both arms, L_M = R(E_M, g)
  B6  I_t = q(z0I, tI, eI)                                              L_I = mean(E_I) over the real latent
  B7  I_t = where(g, q(z0I, tI, eI), q(zPRE, tI, eI))                   L_I = R(E_I, g)

Sampling (one shared DDIM clock): before each forward and after each step the outside of g is reset with the
stream's own initial noise at the current / next t; after the last step it becomes the clean anchor (z_bg for
the label, zPRE for the B7 image). B6 never touches its image row.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import scope

ARMS = {"B6": ("global", "all"), "B7": ("pre_anchor_F", "roi_F")}


def q(schedule, x, t, e):
    """One row: x and e are [1, 4, D, H, W]; t an int or a one-element tensor."""
    return schedule.add_noise(x, e, torch.as_tensor(t, dtype=torch.int64).reshape(1))


@dataclass(frozen=True)
class Policy:
    arm: str
    image_policy: str
    image_loss: str
    label_policy: str = "roi_F"

    def __post_init__(self):
        if self.arm not in ARMS or (self.image_policy, self.image_loss) != ARMS[self.arm]:
            raise ValueError(f"{self.arm}: image policy {self.image_policy}/{self.image_loss} is not this arm's")
        if self.label_policy != "roi_F":
            raise ValueError("Both arms use the label policy roi_F")

    @property
    def anchored(self):
        return self.image_policy == "pre_anchor_F"

    # ------------------------------------------------------------------------------------- training ----
    def train_inputs(self, schedule, *, z0_image, z0_label, z_pre, z_bg, eps_image, eps_label, t_image, t_label, g):
        label = scope.where(g, q(schedule, z0_label, t_label, eps_label), q(schedule, z_bg, t_label, eps_label))
        image = q(schedule, z0_image, t_image, eps_image)
        if self.anchored:
            image = scope.where(g, image, q(schedule, z_pre, t_image, eps_image))
        return image, label

    def losses(self, err_image, err_label, g, *, name=""):
        """(L_I, L_M) from squared errors [1, 4, D, H, W] of the unpadded output."""
        if not bool(g.any()):
            raise scope.ScopeError(f"{name}: empty latent scope g; training refuses an empty domain")
        loss_label = scope.masked_mse(err_label, g, name=f"{name} L_M")
        if self.image_loss == "all":
            loss_image = err_image.mean()
            if not torch.isfinite(loss_image):
                raise scope.ScopeError(f"{name}: non-finite L_I")
        else:
            loss_image = scope.masked_mse(err_image, g, name=f"{name} L_I")
        return loss_image, loss_label

    # ------------------------------------------------------------------------------------- sampling ----
    def anchor_label(self, schedule, z, *, t, z_bg, eps0, g):
        outside = z_bg if t is None else q(schedule, z_bg, t, eps0)
        return scope.where(g, z, outside)

    def anchor_image(self, schedule, z, *, t, z_pre, eps0, g):
        if not self.anchored:
            return z
        outside = z_pre if t is None else q(schedule, z_pre, t, eps0)
        return scope.where(g, z, outside)


def from_config(cfg):
    p = cfg["policy"]
    return Policy(cfg["arm"], p["image_policy"], p["image_loss"], p["label_policy"])
