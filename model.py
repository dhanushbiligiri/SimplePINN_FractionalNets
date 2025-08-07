import torch.nn as nn

class PINN_Fractional(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PINN_Fractional, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, output_dim)
        )
    def forward(self, x):
        return self.net(x)

