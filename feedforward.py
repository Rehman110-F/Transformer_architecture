import torch
import torch.nn as nn
import torch.optim as optim 
import torch.utils.data as data
import math
import copy

"""
This part also explained well in the previous modules.
We pass here the self-attention output of the encoder in the encoder part, and the cross-attention output of the decoder in the decoder part, and these layers evaluate the inputs and learn the patterns.

Here, d_ff = 2048 (or any value you set). 2048 is usually enough to learn complex patterns.  

We also add ReLU for non-linearity. In a linear layer, ReLU removes the negative part of the output, and the remaining positive part is combined with other linear + ReLU outputs to create non-linear patterns.
"""

class PositionWiseFeedForward(nn.Module):
    def __init__(self , d_model , d_ff):
        super(PositionWiseFeedForward ,self).__init__()
        self.fc1 = nn.Linear(d_model , d_ff)
        self.fc2 = nn.Linear(d_ff , d_model)
        self.relu = nn.ReLU()
    def forward(self , x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
    
