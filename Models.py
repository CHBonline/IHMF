import torch
import torch.nn as nn
import torch.nn.functional as F
from models.time_sampler import sample_two_timesteps
from models.ema import init_ema, update_ema_net
import math
from models.IHD import DCTBlur

class Model(nn.Module):
    def __init__(self, arch, args, net_configs):
        super(Model, self).__init__()
        self.net = arch(**net_configs)
        self.args = args

        self.register_buffer("num_updates", torch.tensor(0))
        self.net_ema = init_ema(self.net, arch(**net_configs), args.ema_decay)

        self.ema_decays = args.ema_decays
        for i, ema_decay in enumerate(self.ema_decays):
            self.add_module(f"net_ema{i + 1}", init_ema(self.net, arch(**net_configs), ema_decay))

    def update_ema(self):
        self.num_updates += 1
        num_updates = self.num_updates
        update_ema_net(self.net, self.net_ema, num_updates)
        for i in range(len(self.ema_decays)):
            update_ema_net(self.net, self._modules[f"net_ema{i + 1}"], num_updates)

    def forward_with_loss(self, x, aug_cond):
        device = x.device
        dtype = x.dtype
        B, C, H, W = x.shape
        t, r = sample_two_timesteps(self.args, num_samples=B, device=device)
        e = torch.randn_like(x)
        t_ = t.view(B, 1, 1, 1)
        one_minus_t = 1.0 - t_ 
        one_minus_t = one_minus_t.clamp(min=1e-4)
        mu_t_IHD, delta_ut = DCTBlur(x, one_minus_t, scale=self.args.blur_scale)

        sigma = getattr(self.args, "noise_scale", 1.0)
        
        e_raw = torch.randn_like(x)
        e = e_raw * sigma

        z = one_minus_t * mu_t_IHD + t_ * e
        v = - mu_t_IHD + delta_ut + e

        def u_func(z, t, r):
            h = t - r
            return self.net(z, (t.view(-1), h.view(-1)),  aug_cond)

        dtdt = torch.ones_like(t)
        drdt = torch.zeros_like(r)

        with torch.amp.autocast("cuda", enabled=False):
            u_pred, dudt = torch.func.jvp(u_func,(z, t, r),(v, dtdt, drdt))
            h_ = (t - r).view(B, 1, 1, 1)
            u_tgt = (v - h_ * dudt).detach()

            loss = (u_pred - u_tgt) ** 2
            loss = loss.sum(dim=(1, 2, 3))

            adp_wt = (loss.detach() + self.args.norm_eps) ** self.args.norm_p
            loss = loss / adp_wt

            loss = loss.mean()

        return loss


    def sample(
        self,
        x,                
        net=None,
        eps=1e-4,         
        clamp_one_minus_t=1e-4,
        steps=1,
    ):
        net = net if net is not None else self.net_ema
        # net.eval()

        device = x.device
        dtype = x.dtype
        B, C, H, W = x.shape

        t0 = 1.0 - float(eps)
        t = torch.full((B,), t0, device=device, dtype=dtype)
        r = torch.zeros((B,), device=device, dtype=dtype)
        h = t - r
        t_ = t.view(B, 1, 1, 1)
        one_minus_t = (1.0 - t_).clamp(min=clamp_one_minus_t)

        mu_IHD, _ = DCTBlur(x, one_minus_t, scale=self.args.blur_scale)

        sigma = getattr(self.args, "noise_scale", 1.0)
        e_raw = torch.randn_like(x)
        e = e_raw * sigma
        z = one_minus_t * mu_IHD + t_ * e
        time_seq = torch.linspace(t0, 0, steps + 1, device=device, dtype=dtype)

        for i in range(steps):
            t_curr = time_seq[i]
            t_next = time_seq[i+1]
            dt = t_curr - t_next 
            t_input = torch.full((B,), t_curr, device=device, dtype=dtype)
            h_input = t_input 
            u = net(z, (t_input, h_input), aug_cond=None)
            z = z - u * dt.view(1, 1, 1, 1)

        return z



