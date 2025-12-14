import torch
import torch.nn as nn
import torch.optim as optim 
import torch.utils.data as data
import math
import copy

"""
I made these files and they are explained above or below:
"""
from multihead import MultiHeadAttention
from positional import PositionalEncoding
from feedforward import PositionWiseFeedForward
from Encoder import EncoderLayer
from Decoder import DecoderLayer

"""
In PyTorch, nn.Module is the base class for all neural network models. 
Essentially, whenever you define a neural network (like a simple feedforward network, 
CNN, or Transformer), you inherit from nn.Module. It provides the structure and utilities 
for building, training, and managing neural networks.
"""
class Transformer(nn.Module):
    """
    Constructor parameters explained:
    
    src_vocab_size = Total number of unique tokens in the source vocabulary (encoder input).
    
    tgt_vocab_size = Total number of unique tokens in the target vocabulary (decoder input/output).
    
    d_model = Model dimension. Each token embedding will be represented in d_model dimensional space.
    
    num_heads = Number of attention heads. We split the input token embedding vector and pass 
                portions to each head. Each head learns unique patterns from the sequence, 
                and their outputs are concatenated at the end.
    
    num_layers = Number of Transformer blocks (layers) stacked on top of each other.
                 The input first goes through the first block, its output is passed to the 
                 second block, and so on. Each block refines and learns more complex patterns 
                 from the previous block's output.
    
    d_ff = Dimension of the feed-forward network's hidden layer. This is a sub-layer inside 
           each Transformer block. It takes the output from the multi-head attention sub-layer 
           and refines it, producing a processed vector of the same size (d_model).
    
    max_length_seq = Maximum number of tokens in a sequence that the Transformer can process 
                     at once. The model learns the context and relationships between tokens 
                     within this sequence. Any sequence longer than this needs to be truncated 
                     or split into smaller chunks.
    
    dropout = Dropout probability for regularization to prevent overfitting.
    """
    def __init__(self, src_vocab_size, tgt_vocab_size,
                 d_model, num_heads, num_layers, d_ff, max_length_seq, dropout):
        """
        Calls the constructor of the parent class (nn.Module).
        This ensures that our Transformer class inherits all the functionality of nn.Module,
        like tracking layers, parameters, and supporting methods such as forward() and parameters().
        """
        super(Transformer, self).__init__()
        
        """
        Encoder embedding layer:
        src_vocab_size is the total number of unique tokens in the input vocabulary.
        Each input token is represented as a vector of size d_model (its embedding).
        When a sequence of tokens is passed to the encoder, each token is converted 
        to a d_model-dimensional embedding vector.
        """
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        
        """
        Decoder embedding layer:
        tgt_vocab_size is the total number of unique tokens we can provide to the decoder.
        Each token gets an embedding of size d_model.
        Note: tgt_vocab_size is also the number of possible outputs that the model can predict.
        """
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        """
        Positional Encoding:
        When the Transformer takes the whole sequence as input, there's a need for position 
        vectors that represent the position of each token in the sequence so the model can learn 
        positional relationships. For example, "school go to" and "go to school" are different 
        and have different meanings.
        
        This PositionalEncoding module is made by me and will be explained further.
        It adds positional information to each token's embedding. It takes d_model (the embedding 
        vector size) and max_length_seq (maximum sequence length).
        How this works is explained in the PositionalEncoding module.
        """
        self.positional_encoding = PositionalEncoding(d_model, max_length_seq)

        """
        Encoder and Decoder Layer Stacks:
        As explained above, the Transformer has stacks of layers for both encoder and decoder.
        One input is passed through all stacks to learn more complex patterns. The input to 
        the next layer is the output of the previous layer.
        
        EncoderLayer and DecoderLayer are modules I made and will be explained later.
        nn.ModuleList is like a container that creates a stack of neural network layers.
        """
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])

        """
        Final linear layer:
        This is the last layer that takes each token embedding of size d_model and predicts 
        tgt_vocab_size logits (one for each possible output token).
        """
        self.fc = nn.Linear(d_model, tgt_vocab_size)
        
        """
        Dropout layer helps prevent overfitting by randomly setting some neurons to zero 
        during training.
        """
        self.dropout = nn.Dropout(dropout)

    def generate_mask(self, src, tgt):
        """
        This function generates masks for the source and target sequences.
        
        What are masks?
        Masks are tensors that help us ignore certain values in src or tgt during training.
        Specifically, we use masks to ignore padding tokens (zeros) that we add to sequences 
        to make all sequences the same length when feeding them to the Transformer.
        These padding tokens have no real meaning, so we need masks to tell the model to ignore them.
        
        Source mask (padding mask for encoder):
        src has shape (batch_size, max_seq_length).
        src != 0 creates a boolean mask where True means the token is not padding.
        We add extra dimensions using unsqueeze to make it compatible with attention mechanisms.
        Final shape: (batch_size, 1, 1, max_seq_length).
        The extra dimensions are added for broadcasting during attention computation (explained further).
        """
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        
        """
        Target mask (padding mask for decoder):
        Similar to src_mask, but unsqueeze(3) adds the dimension at position 3 instead.
        Final shape: (batch_size, 1, max_seq_length, 1).
        """
        tgt_mask = (tgt != 0).unsqueeze(1).unsqueeze(3)
        
        """
        Get the sequence length from target.
        tgt has shape (batch_size, max_seq_len), so tgt.size(1) = max_seq_len.
        """
        seq_length = tgt.size(1)
        
        """
        No-peak mask (look-ahead mask for decoder):
        This mask is applied to the decoder inputs (tgt).
        
        Why do we need it?
        We use the no-peak mask to ensure that during training, when predicting token i,
        the model can only look at tokens 0 to i-1, not future tokens.
        For example:
        - When predicting token 1, we only see token 0.
        - When predicting token 2, we only see tokens 0 and 1.
        This mimics the autoregressive behavior during inference.
        
        We need this because we want each token to attend only to previous tokens in the sequence,
        not to future tokens (which it wouldn't have access to during actual generation).
        
        How the code works:
        1. torch.ones(1, seq_length, seq_length) creates a matrix of ones.
        2. torch.triu(..., diagonal=1) creates an upper triangular matrix, but diagonal=1 
           shifts the diagonal one step above the main diagonal.
        3. We use (1 - ...) to flip it, giving us a lower triangular matrix (including diagonal).
        4. .bool() converts it to boolean type.
        
        I suggest understanding this line from an AI tool with context - it will explain it well.
        Final shape: (1, seq_length, seq_length).
        """
        no_peak_mask = (1 - torch.triu(torch.ones(1, seq_length, seq_length), diagonal=1)).bool()
        
        """
        Combine padding mask and no-peak mask for the target:
        We apply a bitwise AND operation on tgt_mask and no_peak_mask because both are for the decoder.
        
        You might wonder: how does this work when tgt_mask has shape (batch_size, 1, seq_len, 1) 
        and no_peak_mask has shape (1, seq_len, seq_len)?
        
        This is where PyTorch broadcasting comes in! Broadcasting allows tensors of different sizes 
        to become compatible during operations without explicitly changing them in memory.
        I recommend learning about broadcasting in PyTorch.
        
        Final tgt_mask shape: (batch_size, 1, seq_len, seq_len) after broadcasting.
        """
        tgt_mask = tgt_mask & no_peak_mask
        return src_mask, tgt_mask
    
    def forward(self, src, tgt):
        """
        This function runs automatically when an instance of a class inherited from nn.Module 
        is called.
        """
        
        """
        Generate masks for source and target sequences as discussed above.
        """
        src_mask, tgt_mask = self.generate_mask(src, tgt)
        
        """
        Process source embeddings:
        1. encoder_embedding takes src with shape (batch_size, max_seq_len) and converts it 
           to (batch_size, max_seq_len, d_model), where d_model is the embedding vector size 
           for one token.
        2. The nn.Embedding layer maps token IDs (0 to src_vocab_size-1) to vector embeddings 
           of size d_model.
        3. After applying encoder_embedding, we add positional encodings (explained in the 
           PositionalEncoding module).
        4. Finally, we apply dropout to randomly zero out some values for regularization.
        
        Got it, dear?
        """
        src_embedded = self.dropout(self.positional_encoding(self.encoder_embedding(src)))
        
        """
        Process target embeddings:
        Same process as src_embedded - embedding → positional encoding → dropout.
        """
        tgt_embedded = self.dropout(self.positional_encoding(self.decoder_embedding(tgt)))
        
        """
        Pass through encoder layers:
        src_embedded → embedding + positional encoding
        enc_output → output after each encoder layer
        
        This is the starting input to the encoder stack. We assign it to enc_output 
        to make the code more readable (see the loop below).
        """
        enc_output = src_embedded

        """
        Loop through encoder layer stack:
        self.encoder_layers is the list of stacked layers created above.
        We pass the input embedding through all encoder layers in the stack.
        Each layer takes the previous layer's output as input.
        How enc_layers works is explained in the EncoderLayer module.
        
        Hope you got this, my dear.
        """
        for enc_layers in self.encoder_layers:
            enc_output = enc_layers(enc_output, src_mask)

        """
        Pass through decoder layers:
        Same scenario as above, but now we pass through the decoder stack of layers.
        """
        dec_output = tgt_embedded
        
        """
        Loop through decoder layer stack:
        self.decoder_layers is the list of stacked layers created above.
        How dec_layers works is explained in the DecoderLayer module.
        """
        for dec_layers in self.decoder_layers:
            dec_output = dec_layers(dec_output, enc_output, src_mask, tgt_mask)

        """
        Final output layer:
        This is the final linear layer that takes each token embedding and predicts 
        tgt_vocab_size logits (one score for each possible output token).
        
        This layer is NOT included in the decoder stack - it comes after the decoder 
        has finished all its attention + feed-forward processing.
        
        The decoder returns (batch_size, seq_len, d_model).
        But to predict tokens, we need (batch_size, seq_len, tgt_vocab_size).
        So this layer converts d_model → tgt_vocab_size. That's it - this is the final output (logits).
        """
        output = self.fc(dec_output)
        return output
