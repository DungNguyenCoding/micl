"""Inherited Flipout/ResNet20 computations; generalized dataset/model interface.

Adapted from the user-supplied bayesfl stage41/model.py. See PROVENANCE.md.
Deterministic BatchNorm is explicit nuisance state, not a Gaussian coordinate.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F



def inverse_softplus(sigma: torch.Tensor) -> torch.Tensor:
    return sigma + torch.log(-torch.expm1(-sigma))


def signs(x: torch.Tensor, channels: int, conv: bool) -> torch.Tensor:
    shape = (x.shape[0], channels, 1, 1) if conv else (x.shape[0], channels)
    return (torch.randint(0, 2, shape, device=x.device) * 2 - 1).to(x.dtype)


class FlipoutOp(nn.Module):
    def __init__(self, cin, cout, *, conv, stride=1, bayesian=True, sigma0=.01):
        super().__init__()
        self.cin, self.cout, self.conv, self.stride = cin, cout, conv, stride
        self.bayesian = bayesian
        shape = (cout, cin, 3, 3) if conv else (cout, cin)
        self.weight_mu = nn.Parameter(torch.empty(shape))
        self.bias_mu = nn.Parameter(torch.zeros(cout))
        with torch.no_grad():
            if conv:
                nn.init.kaiming_normal_(self.weight_mu, mode='fan_in', nonlinearity='relu')
            else:
                nn.init.normal_(self.weight_mu, std=cin**-.5)
        if bayesian:
            self.weight_rho = nn.Parameter(inverse_softplus(torch.full(shape, sigma0)))
            self.bias_rho = nn.Parameter(inverse_softplus(torch.full((cout,), sigma0)))

    def op(self, x, w, b=None):
        if self.conv:
            return F.conv2d(x, w, b, stride=self.stride, padding=1)
        return F.linear(x, w, b)

    def forward(self, x, sample=True):
        if not self.bayesian or not sample:
            return self.op(x, self.weight_mu, self.bias_mu)
        dw = F.softplus(self.weight_rho) * torch.randn_like(self.weight_mu)
        db = F.softplus(self.bias_rho) * torch.randn_like(self.bias_mu)
        si = signs(x, self.cin, self.conv)
        so = signs(x, self.cout, self.conv)
        # Shared bias perturbation is intentionally NOT sign-flipped.
        return self.op(x, self.weight_mu, self.bias_mu + db) + so * self.op(x * si, dw)


class Block(nn.Module):
    def __init__(self, cin, cout, stride, *, bayesian, sigma0):
        super().__init__()
        self.cin, self.cout, self.stride = cin, cout, stride
        self.conv1 = FlipoutOp(cin, cout, conv=True, stride=stride, bayesian=bayesian, sigma0=sigma0)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = FlipoutOp(cout, cout, conv=True, bayesian=bayesian, sigma0=sigma0)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, sample=True):
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x, sample))), sample))
        if self.stride != 1 or self.cin != self.cout:
            pad = (self.cout - self.cin) // 2
            shortcut = F.pad(x[:, :, ::self.stride, ::self.stride], (0, 0, 0, 0, pad, pad))
        else:
            shortcut = x
        return F.relu(out + shortcut)



class GaussianNetwork(nn.Module):
    def ops(self):
        return [(n, m) for n, m in self.named_modules() if isinstance(m, FlipoutOp)]

    def means(self):
        return [p for _, m in self.ops() for p in (m.weight_mu, m.bias_mu)]

    def rhos(self):
        return [p for _, m in self.ops() for p in (m.weight_rho, m.bias_rho)] if self.bayesian else []

    def bn_layers(self):
        return [(n, m) for n, m in self.named_modules() if isinstance(m, nn.BatchNorm2d)]

    def bn_affine(self):
        return [p for _, m in self.bn_layers() for p in (m.weight, m.bias)]

    def bn_tensors(self):
        return [p for _, m in self.bn_layers() for p in (m.weight, m.bias, m.running_mean, m.running_var)]

    def layout(self):
        return [{'name': n + '.' + name, 'shape': list(p.shape), 'size': p.numel()}
                for n, m in self.ops() for name, p in (('weight', m.weight_mu), ('bias', m.bias_mu))]

    @torch.no_grad()
    def flat_mean(self):
        return flatten(self.means()).detach()

    @torch.no_grad()
    def flat_precision(self):
        return F.softplus(flatten(self.rhos())).double().pow(-2)

    @torch.no_grad()
    def flat_bn(self):
        return flatten(self.bn_tensors()).detach()

    @torch.no_grad()
    def load_global(self, mean, precision, bn):
        copy_flat(self.means(), mean)
        if self.bayesian:
            if precision is None or not torch.isfinite(precision).all() or not (precision > 0).all():
                raise ValueError('Expected proper Gaussian precision')
            copy_flat(self.rhos(), inverse_softplus(precision.double().rsqrt()).float())
        elif precision is not None:
            raise ValueError('Point model cannot receive precision')
        copy_flat(self.bn_tensors(), bn)
        # Fixed momentum=.1: counters do not affect BN computations.
        # No int counter is included in this simulator's modeled payload.
        for _, m in self.bn_layers():
            m.num_batches_tracked.zero_()

    def bn_dict(self):
        return {f'{n}.{key}': getattr(m, key).detach().cpu().clone()
                for n, m in self.bn_layers()
                for key in ('weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked')}


class ResNet20(GaussianNetwork):
    def __init__(self, *, bayesian=True, sigma0=.01, channels=3, classes=10):
        super().__init__()
        self.bayesian = bayesian
        # Registration order is part of the wire layout (fc first).
        self.fc = FlipoutOp(64, classes, conv=False, bayesian=bayesian, sigma0=sigma0)
        self.conv1 = FlipoutOp(channels, 16, conv=True, bayesian=bayesian, sigma0=sigma0)
        self.bn1 = nn.BatchNorm2d(16)
        blocks = []
        cin = 16
        for cout in (16, 32, 64):
            for j in range(3):
                stride = 2 if j == 0 and cin != cout else 1
                blocks.append(Block(cin, cout, stride, bayesian=bayesian, sigma0=sigma0))
                cin = cout
        self.layers = nn.ModuleList(blocks)

    def forward(self, x, sample=True):
        x = F.relu(self.bn1(self.conv1(x, sample)))
        for block in self.layers:
            x = block(x, sample)
        return self.fc(x.mean(dim=(2, 3)), sample)


def flatten(tensors):
    return torch.cat([p.reshape(-1) for p in tensors]) if tensors else torch.empty(0)


@torch.no_grad()
def copy_flat(tensors, vector):
    if vector.ndim != 1 or vector.numel() != sum(p.numel() for p in tensors):
        raise ValueError('Flat layout mismatch')
    for p, v in zip(tensors, vector.split([p.numel() for p in tensors])):
        p.copy_(v.view(p.shape))



class LeNet(GaussianNetwork):
    """MNIST-compatible Bayesian/deterministic CNN; no BatchNorm."""
    def __init__(self, *, bayesian=True, sigma0=.05, channels=1, classes=10):
        super().__init__()
        self.bayesian = bayesian
        self.conv1 = FlipoutOp(channels, 16, conv=True, bayesian=bayesian, sigma0=sigma0)
        self.conv2 = FlipoutOp(16, 32, conv=True, bayesian=bayesian, sigma0=sigma0)
        self.fc1 = FlipoutOp(32*4*4, 64, conv=False, bayesian=bayesian, sigma0=sigma0)
        self.fc2 = FlipoutOp(64, classes, conv=False, bayesian=bayesian, sigma0=sigma0)

    def forward(self, x, sample=True):
        x = F.max_pool2d(F.relu(self.conv1(x, sample)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x, sample)), 2)
        x = F.adaptive_avg_pool2d(x, (4,4)).flatten(1)
        return self.fc2(F.relu(self.fc1(x, sample)), sample)


class Tiny(GaussianNetwork):
    """Small genuine Bayesian model for CPU integration tests, not a benchmark."""
    def __init__(self, *, bayesian=True, sigma0=.05, channels=1, classes=10):
        super().__init__()
        self.bayesian = bayesian
        self.fc1 = FlipoutOp(channels*4, 8, conv=False, bayesian=bayesian, sigma0=sigma0)
        self.fc2 = FlipoutOp(8, classes, conv=False, bayesian=bayesian, sigma0=sigma0)

    def forward(self, x, sample=True):
        x = F.adaptive_avg_pool2d(x, (2,2)).flatten(1)
        return self.fc2(torch.tanh(self.fc1(x, sample)), sample)
