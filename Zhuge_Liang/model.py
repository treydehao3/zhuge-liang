# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class AlphaChickenNet(nn.Module):
    """
    AlphaZero-style policy + value network for the 8x8 chicken game.

    Input:  (batch, C, 8, 8) feature planes
    Output:
      - policy_logits: (batch, 12)  # 4 directions x 3 move types
      - value:         (batch, 1)   # in [-1, 1]
    """
    def __init__(self, in_channels: int, num_actions: int = 12):
        super().__init__()

        # Shared trunk – small but decent; expand if you have time/compute.
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # Policy head
        self.policy_conv = nn.Conv2d(64, 32, kernel_size=1)  # 1x1 conv
        self.policy_fc = nn.Linear(32 * 8 * 8, num_actions)

        # Value head
        self.value_conv = nn.Conv2d(64, 32, kernel_size=1)
        self.value_fc1 = nn.Linear(32 * 8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch, C, 8, 8)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Policy
        p = F.relu(self.policy_conv(x))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value
        v = F.relu(self.value_conv(x))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))  # [-1, 1]

        return policy_logits, v
