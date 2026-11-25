"""Differentiable short-term synaptic memory for newest-first event sequences."""
import math

import torch
from torch import nn


class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        return (value >= 0).to(value.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (value,) = ctx.saved_tensors
        return grad_output / (1.0 + value.abs()).square()


class NeuromorphicSTM(nn.Module):
    """Process events oldest first; masked positions leave every state untouched."""

    def __init__(self, width: int, slots: int = 8, top_k_events: int = 0, soft_reset: bool = True,
                 use_astrocyte: bool = False):
        super().__init__()
        if slots < 1 or top_k_events < 0:
            raise ValueError("slots must be positive and top_k_events nonnegative")
        self.slots = slots
        self.top_k_events = top_k_events
        self.soft_reset = soft_reset
        self.use_astrocyte = use_astrocyte
        self.input_projection = nn.Linear(width, width)
        self.beta_projection = nn.Linear(width, width)
        nn.init.zeros_(self.beta_projection.weight)
        nn.init.zeros_(self.beta_projection.bias)
        decays = torch.exp(torch.linspace(math.log(0.5), math.log(0.99), width))
        self.log_tau_base = nn.Parameter(torch.logit(decays))
        self.logit_recovery = nn.Parameter(torch.full((width,), -2.0))
        self.logit_facilitation_decay = nn.Parameter(torch.full((width,), -2.0))
        self.logit_utilization = nn.Parameter(torch.full((width,), -1.0))
        self.log_threshold = nn.Parameter(torch.full((width,), -1.0))
        self.reset_scale = nn.Parameter(torch.tensor(0.1))
        self.event_projection = nn.Linear(width, width) if top_k_events else None
        self.slot_projection = nn.Linear(3 * width, slots * width)
        self.width = width
        if use_astrocyte:
            self.astro_logit_decay = nn.Parameter(torch.tensor(3.0))
            self.astro_strength = nn.Parameter(torch.tensor(0.0))

    def forward(self, events: torch.Tensor, padding: torch.Tensor):
        batch, length, width = events.shape
        # Linear projections are batched before the recurrent scan.
        with torch.autocast(device_type=events.device.type, enabled=False):
            events = events.float().masked_fill(padding[..., None], 0)
            drive = self.input_projection(events)
            beta = torch.sigmoid(self.log_tau_base + self.beta_projection(events))
            state = events.new_zeros((batch, width))
            resource = torch.ones_like(state)
            utilization = torch.sigmoid(self.logit_utilization).expand_as(state)
            spike = torch.zeros_like(state)
            if self.use_astrocyte:
                astro = events.new_zeros((batch, 1))
                astro_decay = torch.sigmoid(self.astro_logit_decay)
            pooled = torch.zeros_like(state)
            pool_weight = torch.zeros((batch, 1), device=events.device)
            recovery = torch.sigmoid(self.logit_recovery)
            decay = torch.sigmoid(self.logit_facilitation_decay)
            base_u = torch.sigmoid(self.logit_utilization)
            threshold = self.log_threshold.exp()
            states = []
            spikes = []
            for index in range(length - 1, -1, -1):
                valid = ~padding[:, index, None]
                next_u = utilization + decay * (base_u - utilization)
                next_u = next_u + base_u * (1 - next_u)
                next_x = resource + recovery * (1 - resource)
                current = next_u * next_x * drive[:, index]
                if self.use_astrocyte:
                    # The previous slow activity modulates transmission for this event.
                    current = current * (1 + torch.tanh(self.astro_strength) * astro)
                next_x = next_x * (1 - next_u)
                next_v = beta[:, index] * state + (1 - beta[:, index]) * current
                if self.soft_reset:
                    next_v = next_v - self.reset_scale * spike * threshold
                next_s = SpikeFn.apply(next_v - threshold)
                if self.use_astrocyte:
                    activity = torch.tanh(drive[:, index].abs().mean(dim=-1, keepdim=True))
                    next_astro = astro_decay * astro + (1 - astro_decay) * activity
                    astro = torch.where(valid, next_astro, astro)
                state = torch.where(valid, next_v, state)
                resource = torch.where(valid, next_x, resource)
                utilization = torch.where(valid, next_u, utilization)
                spike = torch.where(valid, next_s, spike)
                weight = (1 + next_s) * valid
                pooled = pooled + weight * next_v
                pool_weight = pool_weight + valid.float()
                if self.top_k_events:
                    states.append(state)
                    spikes.append(spike)
            pooled = pooled / pool_weight.clamp_min(1)
            summary = torch.cat([state, pooled, utilization * resource], dim=-1)
            slots = self.slot_projection(summary).reshape(batch, self.slots, width)
            slot_pad = torch.zeros((batch, self.slots), dtype=torch.bool, device=events.device)
            if not self.top_k_events or not length:
                return slots, slot_pad
            states = torch.stack(states[::-1], dim=1)
            spikes = torch.stack(spikes[::-1], dim=1)
            salience = states.abs().mean(-1).masked_fill(padding, -torch.inf)
            k = min(self.top_k_events, length)
            # Stable ties keep the newest event and do not depend on the padded length.
            indices = salience.argsort(dim=1, descending=True, stable=True)[:, :k]
            selected = indices[..., None].expand(-1, -1, width)
            event_tokens = events.gather(1, selected) + self.event_projection(
                states.gather(1, selected)) * (1 + spikes.gather(1, selected))
            event_pad = padding.gather(1, indices)
            return torch.cat([slots, event_tokens], dim=1), torch.cat([slot_pad, event_pad], dim=1)
