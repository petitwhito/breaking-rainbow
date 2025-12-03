"""
Neural Network Architectures for DQN
Includes: Standard DQN, Dueling, NoisyNet, C51 (Distributional)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorised Gaussian NoisyNet layer (Fortunato et al., 2018)."""
    
    def __init__(self, in_features, out_features, std_init=0.5):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))

    def _scale_noise(self, size, device):
        x = torch.randn(size, device=device)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        device = self.weight_epsilon.device
        epsilon_in = self._scale_noise(self.in_features, device)
        epsilon_out = self._scale_noise(self.out_features, device)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, input):
        if self.training:
            return F.linear(input, self.weight_mu + self.weight_sigma * self.weight_epsilon,
                            self.bias_mu + self.bias_sigma * self.bias_epsilon)
        else:
            return F.linear(input, self.weight_mu, self.bias_mu)


class CategoricalDQN(nn.Module):
    """C51 Distributional DQN with optional Dueling streams (Bellemare et al., 2017)."""
    
    def __init__(self, input_channels=4, num_actions=4, num_atoms=51, 
                 v_min=-10, v_max=10, dueling=True, noisy=False, std_init=0.5):
        super(CategoricalDQN, self).__init__()
        
        self.num_actions = num_actions
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.dueling = dueling
        self.noisy = noisy
        
        self.register_buffer('support', torch.linspace(v_min, v_max, num_atoms))
        self.delta_z = (v_max - v_min) / (num_atoms - 1)
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        conv_output_size = 64 * 7 * 7
        
        Linear = NoisyLinear if noisy else nn.Linear
        
        if self.dueling:
            if noisy:
                self.fc_value = nn.Sequential(
                    NoisyLinear(conv_output_size, 512, std_init),
                    nn.ReLU(),
                    NoisyLinear(512, num_atoms, std_init)
                )
                self.fc_advantage = nn.Sequential(
                    NoisyLinear(conv_output_size, 512, std_init),
                    nn.ReLU(),
                    NoisyLinear(512, num_actions * num_atoms, std_init)
                )
            else:
                self.fc_value = nn.Sequential(
                    nn.Linear(conv_output_size, 512),
                    nn.ReLU(),
                    nn.Linear(512, num_atoms)
                )
                self.fc_advantage = nn.Sequential(
                    nn.Linear(conv_output_size, 512),
                    nn.ReLU(),
                    nn.Linear(512, num_actions * num_atoms)
                )
        else:
            if noisy:
                self.fc1 = NoisyLinear(conv_output_size, 512, std_init)
                self.fc2 = NoisyLinear(512, num_actions * num_atoms, std_init)
            else:
                self.fc1 = nn.Linear(conv_output_size, 512)
                self.fc2 = nn.Linear(512, num_actions * num_atoms)

    def forward(self, x):
        """Returns log-probabilities over atoms for each action: (batch, actions, atoms)."""
        batch_size = x.size(0)
        x = x.float() / 255.0
        
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(batch_size, -1)
        
        if self.dueling:
            value = self.fc_value(x).view(batch_size, 1, self.num_atoms)
            advantage = self.fc_advantage(x).view(batch_size, self.num_actions, self.num_atoms)
            q_atoms = value + advantage - advantage.mean(dim=1, keepdim=True)
        else:
            x = F.relu(self.fc1(x))
            q_atoms = self.fc2(x).view(batch_size, self.num_actions, self.num_atoms)
        
        return F.log_softmax(q_atoms, dim=2)
    
    def get_q_values(self, x):
        """Compute expected Q-values: Q(s,a) = sum_i p_i(s,a) * z_i."""
        log_probs = self.forward(x)
        probs = log_probs.exp()
        return (probs * self.support.unsqueeze(0).unsqueeze(0)).sum(dim=2)
    
    def reset_noise(self):
        """Reset noise in all NoisyLinear layers."""
        if self.noisy:
            for m in self.modules():
                if isinstance(m, NoisyLinear):
                    m.reset_noise()


class DQN(nn.Module):
    """Standard DQN with optional Dueling streams (Wang et al., 2016)."""
    
    def __init__(self, input_channels=4, num_actions=4, dueling=True, noisy=False, std_init=0.5):
        super(DQN, self).__init__()
        self.dueling = dueling
        self.noisy = noisy
        
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        conv_output_size = 64 * 7 * 7
        Linear = NoisyLinear if noisy else nn.Linear
        
        if self.dueling:
            if noisy:
                self.fc_value = nn.Sequential(
                    NoisyLinear(conv_output_size, 512, std_init), nn.ReLU(),
                    NoisyLinear(512, 1, std_init)
                )
                self.fc_advantage = nn.Sequential(
                    NoisyLinear(conv_output_size, 512, std_init), nn.ReLU(),
                    NoisyLinear(512, num_actions, std_init)
                )
            else:
                self.fc_value = nn.Sequential(
                    nn.Linear(conv_output_size, 512), nn.ReLU(), nn.Linear(512, 1)
                )
                self.fc_advantage = nn.Sequential(
                    nn.Linear(conv_output_size, 512), nn.ReLU(), nn.Linear(512, num_actions)
                )
        else:
            self.fc1 = Linear(conv_output_size, 512, std_init) if noisy else nn.Linear(conv_output_size, 512)
            self.fc2 = Linear(512, num_actions, std_init) if noisy else nn.Linear(512, num_actions)

    def forward(self, x):
        x = x.float() / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        
        if self.dueling:
            V = self.fc_value(x)
            A = self.fc_advantage(x)
            return V + (A - A.mean(dim=1, keepdim=True))
        else:
            x = F.relu(self.fc1(x))
            return self.fc2(x)

    def reset_noise(self):
        if self.noisy:
            for m in self.modules():
                if isinstance(m, NoisyLinear):
                    m.reset_noise()