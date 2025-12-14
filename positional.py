import torch
import torch.nn as nn
import torch.optim as optim 
import torch.utils.data as data
import math
import copy

"""
d_model = the size of the token vector embedding
max_seq_len = the length of one sequence
"""

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len):
        super(PositionalEncoding, self).__init__()

        """
        Create a zeros tensor that can hold max_seq_len and d_model dimensions.
        This will be a matrix with zeros, shaped to hold one complete sequence.
        """
        pe = torch.zeros(max_seq_len, d_model)
        
        """
        torch.arange creates an array from 0 to max_seq_len.
        We add a dimension here using unsqueeze(1) so the shape becomes (max_seq_len, 1).
        Why add a dimension? Because we need it for broadcasting (you'll see how this works next).
        """
        positions = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)

        """
        This div_term is part of the formula used when calculating the position for each token.
        I suggest searching for the formula separately since it's difficult to explain fully here.
        However, here's what the code does:
        - torch.arange creates an array: min=0, max=d_model, step_size=2, so we get [0, 2, 4, 6, 8...].
        - Each value is converted to float and multiplied by -(math.log(10000.0) / d_model).
        - Then we take e to the power of that result.
        
        As a first-time learner, you don't need to fully understand the formula right now.
        Just remember it exists here and focus on how it's used in the code.
        """
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))

        """
        Apply the sin and cos functions to compute positional encodings.
        
        Now it's time to calculate the positional encodings. First, let me explain something important:
        Each token is represented as an embedding vector of size d_model. To help the model 
        understand the position of each token in the sequence, we create positional encoding 
        vectors that will later be ADDED to the token embeddings.
        
        For example, if d_model is 512, we create a positional encoding vector of 512 dimensions:
        - At even dimensions (0, 2, 4, 6, 8...), we use the sin function.
        - At odd dimensions (1, 3, 5, 7, 9...), we use the cos function.
        
        This combination of sin and cos creates a unique positional encoding for each position 
        in the sequence.
        
        The formula looks like this:
        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        
        where pos is the position and i is the dimension index.
        
        pe[:, 0::2] means: take all rows (all positions), start at index 0, and step by 2.
        So we're filling the even dimension indices for all positions in the sequence.
        """
        pe[:, 0::2] = torch.sin(positions * div_term)
        """
        Here, (positions * div_term) works due to broadcasting (learn about broadcasting in PyTorch).
        positions has shape (max_seq_len, 1) and div_term has shape (d_model/2,).
        Broadcasting makes the multiplication work element-wise across both dimensions.
        That's why we added the dimension earlier with unsqueeze(1).
        """
        
        """
        Same process for odd indices.
        The positional encoding matrix pe has shape (max_seq_len, d_model),
        which matches the shape of input embeddings (after considering batch dimension).
        """
        pe[:, 1::2] = torch.cos(positions * div_term)

        """
        unsqueeze(0) adds a batch dimension, which helps with broadcasting later.
        During operations, dimensions are reshaped according to the larger tensor.
        
        Why use register_buffer?
        Since positions in the sequence remain the same, there's no need to recalculate them every time.
        Position vectors are fixed and should NOT be updated during backpropagation.
        
        register_buffer tells PyTorch: "This is a tensor I want to save with the model, 
        but it's NOT a learnable parameter."
        
        Benefits:
        - pe will be saved in the model's state_dict → checkpointed when saving the model.
        - It won't receive gradients during backpropagation.
        - Saving them also helps during inference.
        """
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        """
        Here, x is the input embeddings.
        x.shape = [batch_size, seq_len, d_model]
        self.pe.shape = [1, max_seq_len, d_model] (after register_buffer)
        
        Add the positional encoding to the input embeddings.
        x.size(1) is the sequence length. From pe, we select:
        - All of the first dimension (batch)
        - From 0 to x.size(1) in the second dimension (sequence length)
        - All of the third dimension (d_model)
        
        Then we add it to x. Broadcasting will happen automatically:
        pe.size(0) changes from 1 to batch_size of x.size(0), but only during 
        the operation, not in memory. Hope you understand this, dear.
        """
        x = x + self.pe[:, :x.size(1)]
        return x
