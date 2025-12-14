import torch
import torch.nn as nn
import torch.optim as optim 
import torch.utils.data as data
import math
import copy

print("Training.py started")

import config
print("Config imported")

"""
I made this file that imports the Transformer architecture.
"""
from Transformer import Transformer
print("Transformer imported")

"""
I have created the config file that contains just variables and their values.
"""
import config

from Transformer import Transformer
transformer = Transformer(
    config.src_vocab_size, 
    config.tgt_vocab_size,
    config.d_model,
    config.num_heads,
    config.num_layers,
    config.d_ff,
    config.max_length_seq,
    config.dropout
)

"""
Generate random sample data:

torch.randint takes:
- low value (here = 0)
- high value (here = src_vocab_size or tgt_vocab_size)
- shape (64, max_length_seq)

It generates random integer values between 0 and the high value (exclusive).

src_vocab_size = possible number of unique tokens we can pass to the encoder
tgt_vocab_size = possible number of unique tokens we can pass to the decoder 
                 (also the expected output vocabulary size)
"""
src_data = torch.randint(0, config.src_vocab_size, (64, config.max_length_seq))
tgt_data = torch.randint(0, config.tgt_vocab_size, (64, config.max_length_seq))

"""
Training setup:

Loss function:
CrossEntropyLoss with ignore_index=0 will not include padding tokens (value 0) 
when calculating the loss. It ignores both the target value and its corresponding 
predicted value if the target value is 0. Hope you get this.
"""
criterion = nn.CrossEntropyLoss(ignore_index=0)

"""
Optimizer:
Adam optimizer tries to minimize the loss and update the weights using the gradients 
that we calculated during backpropagation.

Parameters explained:
- transformer.parameters(): The model parameters (weights) that will be updated
- lr=0.0001: Learning rate - the step size taken when decreasing the loss
- betas=(0.9, 0.98): Exponential decay rates for the moment estimates (related to gradient momentum)
- eps=1e-9: Small value added to prevent division by zero in the optimizer
"""
optimizer = optim.Adam(
    transformer.parameters(),
    lr=0.0001,
    betas=(0.9, 0.98),
    eps=1e-9
)

"""
Set the model to training mode.
This enables dropout and other training-specific behaviors.
"""
transformer.train()

for epoch in range(config.epochs):
    """
    Clear the gradients from the previous epoch.
    This ensures the previous epoch has no effect on the current epoch.
    """
    optimizer.zero_grad()
    
    """
    Forward pass:
    
    tgt_data[:, :-1] takes all rows and tokens from index 0 to n-1 from each sequence.
    If the size is (64, 10), it becomes (64, 9). But why?
    
    We pass src_data with shape (64, max_len) and tgt_data[:, :-1] to the transformer.
    For the decoder input, we provide a right-shifted sequence. This means we pass 
    tokens 0 to n-1 of each sequence, and the decoder predicts token n.
    
    Then we compare the predicted token n with the actual target token n and 
    evaluate our model's performance.
    
    This is called "teacher forcing" - during training, we feed the model the correct 
    previous tokens to predict the next one.
    """
    output = transformer(src_data, tgt_data[:, :-1])
    
    """
    Calculate loss:
    
    What is contiguous memory?
    It's the storage of tensor elements sequentially, side by side in memory.
    
    When we transpose a matrix or slice it (like we did above with tgt_data[:, :-1]),
    the shape of the tensor changes, but the memory storage sequence remains the same.
    This is not good when we apply operations on the data because the memory arrangement 
    doesn't match the new shape of the matrix.
    
    So we use .contiguous() to rearrange the memory according to the new shape after 
    transpose or slice operations. Get some help from Google about this if needed.
    
    What does view() do?
    The view() function doesn't copy or change memory - it just gives you an interpretation 
    of your data in the shape you need for necessary operations. It can only be performed 
    on contiguous tensor data.
    
    Why reshape with view()?
    output shape from transformer: (batch_size, seq_len, tgt_vocab_size)
    - batch_size = 64
    - seq_len = max_length_seq - 1 (because we input 19 tokens and predict the 20th)
    - tgt_vocab_size = 30000 (for example)
    
    Why is seq_len one less?
    Because for each batch, we have 64 sequences, and each sequence has 20 tokens.
    But we pass 19 tokens to the transformer and predict the 20th token.
    So the output has 19 predictions, each with tgt_vocab_size logits (probabilities 
    for each possible output token).
    
    We use view() because CrossEntropyLoss expects:
    - Predictions: (N, num_classes) where N = total number of predictions
    - Targets: (N,) where N = total number of targets
    
    So we reshape:
    - output: (batch_size * seq_len, tgt_vocab_size) → view(-1, config.tgt_vocab_size)
    - targets: (batch_size * seq_len,) → view(-1)
    
    CrossEntropyLoss compares:
    - One correct class ID (integer) with
    - One vector of logits (size = vocab size)
    
    This is EXACTLY how classification works in deep learning.
    
    Note: tgt_data[:, 1:] takes tokens from index 1 to n (skipping the first token),
    because we want to compare predictions for positions 1 to n with the actual tokens 
    at those positions.
    
    Get help from an AI tool to understand this well if needed.
    """
    loss = criterion(output.contiguous().view(-1, config.tgt_vocab_size), 
                    tgt_data[:, 1:].contiguous().view(-1))
    
    """
    Backward pass:
    Calculate gradients using backpropagation.
    """
    loss.backward()
    
    """
    Update weights:
    Recalculate (update) the weights based on the gradients.
    """
    optimizer.step()
    
    """
    Print progress:
    .item() converts the tensor value to a Python scalar value.
    """
    print(f"Epoch: {epoch+1}, Loss: {loss.item():.4f}")

"""
Save the trained model:
Save the transformer model's weights to a file.
state_dict() contains all the learnable parameters.
"""
torch.save(transformer.state_dict(), "transformer_model.pth")
