import torch
import torch.nn as nn
import torch.optim as optim 
import torch.utils.data as data
import math
import copy

from multihead import MultiHeadAttention
from positional import PositionalEncoding
from feedforward import PositionWiseFeedForward


""" 
d_model = the size of model , the vector size of one token embeddings, the dimentions used to represent one token
num_heads =  the one token vector embedding got divided between the num_heads, and each heads learn its own perspective of the input.  d_model / num_heads = answer,   each head get that answer dimention of input embedding.
d_ff  = feedforward  network dimention. Remember its the hidden dimention , mean  in the ff network the input and output will be of d_model, but inside them the dimention of 2048 (or any used) used that is the d_ff. Hope you got this.
dropout  = just the value of the dropout layer that we pass to the dropout layer.
"""
class DecoderLayer(nn.Module):       
    def __init__(self , d_model, num_heads , d_ff , dropout):
        super(DecoderLayer , self).__init__()
        """
I already explained Multi-Head Attention in the Encoder section.
But in the Decoder, you can see that there are two Attention Heads:
self_attn
cross_attn
If you look at the Transformer architecture, you will see how these two are used.
 1. Self-Attention in the Decoder

self_attn is the masked self-attention of the decoder.
It is trained to predict the next token, so the decoder receives its own input sequence (tgt) as query, key, and value, but in a masked way (future tokens are hidden).
This ensures the decoder predicts one token at a time without seeing the future.

 2. Cross-Attention

The output of the decoder’s self-attention becomes the query for the cross-attention layer.
The key and value come from the encoder output, which is rich in contextual information about the input sequence.

Query → what the decoder is trying to predict

Key/Value → information produced by the encoder about the input

In cross-attention, the model checks whether the decoder’s query information aligns with what the encoder encoded.
Based on this interaction, the decoder predicts the next token.

Finally, we compare the predicted token with the true token, compute the loss, backpropagate, and update the weights.
Position wise Feed Forward Network is the same as discussed in the encoder.
Norm 1 is used for Decoder self_attn
Norm 2 is used for the cross_attn
Norm 3 is used for the FeedForward Network
Also dropout used.
"""
        self.self_attn = MultiHeadAttention(d_model , num_heads)
        self.cross_attn = MultiHeadAttention(d_model , num_heads)   
        self.feed_forward = PositionWiseFeedForward(d_model , d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

"""
In the forward function:
The src_mask and tgt_mask are explained well in the Transformers module.  
We pass x, enc_output, src_mask, and tgt_mask from the Transformer module when we call the DecoderLayer.  

- x is the input (the target sequence we pass to the decoder)  
- enc_output provides the keys and values from the encoder  

For the decoder self-attention, we pass tgt_mask,query, key, and value as x, and get the output.  
Then we apply residual connection, dropout, and normalization (as explained previously).  

Next, for cross-attention:  
- The query comes from the output of self-attention 
- The key and value come from enc_output  
- The src_mask is applied here (we do not use tgt_mask in cross-attention, because tgt_mask is only relevant for decoder self-attention)  

On the cross-attention output, we again apply dropout + normalization, then pass it to the FeedForward network.  
After the feed-forward layer, dropout + normalization** is applied again.  
Finally, the output is returned.
"""

    def forward(self , x , enc_output , src_mask , tgt_mask):
        attn_output = self.self_attn(x , x , x , tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        attn_output = self.cross_attn(x , enc_output , enc_output , src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        ff_output =  self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x
        
