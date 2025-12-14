import torch
import torch.nn as nn
import torch.optim as optim 
import torch.utils.data as data
import math
import copy

from multihead import MultiHeadAttention
from feedforward import PositionWiseFeedForward

"""
d_model = the size of the token vector embedding.

num_heads = we divide the input token embedding vector into multiple heads and pass each part to a separate head. 
Each head learns a unique thing from the sequence, and at the end their information gets concatenated, ok.

d_ff = the size of the hidden layer in the feed-forward network, which is a sub-layer inside each Transformer block. 
It takes the output from the multi-head attention sub-layer and refines it, producing a processed vector of the same size (d_model).

dropout = this is the parameter of the dropout layer, and this parameter decides the amount of dropout used to control overfitting, ok.
"""

class EncoderLayer(nn.Module):
    def __init__(self , d_model, num_heads , d_ff , dropout):
        super(EncoderLayer , self).__init__()
        """
Attention means in a sentence like "I love you", how much the word "love" is related to the word "you". 
Attention checks how strongly each word in the sentence is connected or related to another word.

MultiHeadAttention is the core of the transformer. This is where the input is passed, and from the inputs 
the things are learned like: "what query is asking", "what we have to provide", "what value we provide". 
We shall describe this in detail in the MultiHeadAttention section, ok.

And one thing to remember is that MultiHeadAttention has three types: 
one for the encoder (self-attention head), one for the decoder (self-attention head), 
and another is the cross-attention head (this is also part of the decoder, but it accepts the keys and values 
from the encoder and the query part from the decoder self-attention, ok). 

"Multi" means how many heads we specify; otherwise the mechanism is simply self-attention.

Here we pass a d_model and the num_heads parameters that we used in the attention head.
"""

        self.self_attn = MultiHeadAttention(d_model , num_heads)
        
       """
The position-wise FeedForward network has two layers (you can make more if you want). 
The first layer’s input size is d_model, which means it expects one token vector at a time. 
The output of this first layer can have a dimension like 2048 (this is the d_ff dimension of the feed-forward network). 
The second layer takes this 2048-dimensional vector as input, but its output will be of size d_model.

So this means we pass the output of the attention head into the FeedForward network, 
so it can learn patterns inside each token’s representation.

And "position-wise" means that the feed-forward network is applied to each position (each token vector) independently. 
For example, if the input embedding has 512 dimensions (token + positional embedding combined), 
the feed-forward network processes each position’s 512-dimensional vector separately from others, 
from the first position to the last.  Means if one sequence "i hate you" has the three tokens, i, hate,you then each has the input 512 dim's vector , so the each token has its own position 1=i,2=hate,3=you. And the positionwisefeedforward network handle each token vector indivisually , position 1 first, then second then third, so that means position wise.

That is why it is called position-wise FeedForward. Further explanation will come in its part.
"""

        self.feed_forward = PositionWiseFeedForward(d_model , d_ff)
        
        """
This is the layer of normalization that helps stabilize the training. 
I advise you to see the architecture snapshot from the "Attention is All You Need" paper and notice that 
Norm1 is the layer that normalizes the output of the Self-Attention head, and Norm2 is the layer that 
normalizes the output of the FeedForward Network.

The Dropout layer is added additionally, and its job is to drop some neurons during training so the model 
can prevent overfitting. I hope you get this.
"""


        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

"""
In the forward function:

The attn_output is the output of the attention head, and we pass the self-attention head the input three times: 
one as the query, one as the key, and one as the value.An the mask is also used but in the attention head of decoder.We will see next.

On the attn_output we apply dropout first, and then we add the previous input (x) with the dropouted output 
of the self-attention. After that we apply normalization on it, so we can pass it to the FeedForward Network. 
If you see the architecture snapshot, you can understand this clearly.

And why we add x? This is where the concept of "residual connection" comes in. A residual connection means we add 
the layer input to the layer output and then pass it to the next layer. By doing this, the model remembers the 
previous inputs and does not forget important details during training. I advise learning this concept if you are 
new to it.

ff_output is the output of the FeedForward Network, and we apply the same residual addition + dropout + 
normalization on its output as well. You can see this in the architecture too.
"""

    def forward(self , x , mask):
        #  first apply the self attention
        attn_output = self.self_attn(x , x , x , mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output =  self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

