import torch
import torch.nn.functional as F

def d_loss(d_real_logits, d_fake_logits, real_smooth=1.0):
    y_real = torch.full_like(d_real_logits, real_smooth)
    y_fake = torch.zeros_like(d_fake_logits)
    return (F.binary_cross_entropy_with_logits(d_real_logits, y_real)
          + F.binary_cross_entropy_with_logits(d_fake_logits, y_fake))

def g_loss(d_fake_logits):
    y = torch.ones_like(d_fake_logits)
    return F.binary_cross_entropy_with_logits(d_fake_logits, y)
