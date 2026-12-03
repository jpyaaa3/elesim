"""Trainable CTS mean policy. History is an explicit rollout/minibatch input."""
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F


class CTSActor(nn.Module):
    # Task inputs: one-hot forward/lateral/pivot/planted, remaining body dx/dy (m).
    def __init__(self):
        super().__init__()
        self.student_encoder = nn.Sequential(nn.Linear(225, 512), nn.ELU(), nn.Linear(512, 256),
                                             nn.ELU(), nn.Linear(256, 32))
        self.actor = nn.Sequential(nn.Linear(77, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                   nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))
        self.task_input = nn.Linear(6, 512, bias=False)
        nn.init.zeros_(self.task_input.weight)

    @classmethod
    def from_export(cls, path):
        if sha256(path.read_bytes()).hexdigest() != '3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400':
            raise ValueError('Expected the pinned single CTS 150k export')
        source = torch.jit.load(str(path), map_location='cpu')
        model = cls()
        model.student_encoder.load_state_dict(source.student_encoder.state_dict())
        model.actor.load_state_dict(source.actor.state_dict())
        return model

    def forward(self, history, task):
        latent = F.normalize(self.student_encoder(history.flatten(1)), dim=-1)
        inputs = torch.cat((latent, history[:, -1]), dim=-1)
        hidden = self.actor[0](inputs) + self.task_input(task)
        for layer in list(self.actor.children())[1:]:
            hidden = layer(hidden)
        return hidden


class CTSHistory:
    def __init__(self, lanes, device='cpu'):
        self.frames = torch.zeros(lanes, 5, 45, device=device)
        self.previous = torch.zeros(lanes, 12, device=device)

    def reset(self, lanes):
        self.frames[lanes] = 0
        self.previous[lanes] = 0

    def append(self, sensors):
        observation = torch.cat((sensors, self.previous), dim=-1)
        self.frames = torch.cat((self.frames[:, 1:], observation[:, None]), dim=1)
        return self.frames

    def applied(self, action):
        self.previous.copy_(action.detach())
