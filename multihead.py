import torch
import torch.nn as nn
import torch.optim as optim 
import torch.utils.data as data
import math
import copy

"""
d_model= the dimension of the model
num_heads =  the number of heads on that dimention will be divided and assigned to each head.
i hope now you will understand what i am saying above.


"""
""" 
Self-attention lets the model look at all tokens, decide which ones matter most, and combine their information using learned weights.
"""
class MultiHeadAttention(nn.Module):
    def __init__(self , d_model , num_heads):
        super(MultiHeadAttention , self).__init__()
        
        """ 
        the d_model must divisible by num_heads. If you have the d_model =512 that means each token is represented by the vector that has the dimension 512.  So when we have 4 number of heads, then we 512/4 = 128 . then each head will get the 128 dimentional vector of token. If token =512 dim, 0-127 for head 1, 128-255 dim for head 2, 256-383 for head 3 and 384 - 512 for head 4. Hope you get this. And now each head will focus on the different part of same input and learn its own weights and patterns .
        """
        assert d_model % num_heads == 0 , "d_model must be divisible by num_heads"

        # initial dimensions
        self.d_model = d_model
        self.num_heads = num_heads  
        self.d_k = d_model // num_heads

"""
W_q = query layer → This layer takes the token embedding and transforms it into a 'query' vector. 
                     The query represents what this token is trying to look for or ask about.

W_k = key layer → This layer takes the token embedding and transforms it into a 'key' vector. 
                   The key represents what information this token contains that could match a query.

W_v = value layer → This layer takes the token embedding and transforms it into a 'value' vector. 
                     The value represents the actual information that will be passed forward if 
                     the query matches the key.

W_o = output layer → This layer takes the concatenated outputs(means first the token embedding divided into the heads and after the process they got concatenate again.) of all attention heads and 
                      learns how to refine and combine them into the final representation.
                      
Think of attention like this:

You have 4 students: Shoaib =Knows Linear Algebra, Waleed = Knows the Numerical Methods , Moiz= knows the Coding, Zohaib = Knows the Western Philosophy.
Each student knows something different. That knowledge is their Key.
What they can contribute (their essay content) is their Value.
The teacher asks: "How does a neural network work?"
This question is the Query.
Now the model checks: Whose knowledge is most useful for this question?
Neural networks need Numerical Methods → Waleed = 50% important
Neural networks need Coding → Moiz = 30% important
Neural networks need Linear Algebra → Shoaib = 20% important
Philosophy is not useful → Zohaib = 0% important
These percentages are the attention weights.
Then the model uses these weights to mix their contributions:
50% Waleed’s value
30% Moiz’s value
20% Shoaib’s value
0% Zohaib’s value
The final answer is a weighted combination of the values from the students that are most relevant to the query.
And how these got calculation. This is also explained.

"""
        # linear layers for transforming inputs
        self.W_q = nn.Linear(d_model , d_model)
        self.W_k = nn.Linear(d_model , d_model)
        self.W_v = nn.Linear(d_model , d_model)
        self.W_o = nn.Linear(d_model , d_model)

""" 
Scaled dot-product attention is the procedure and the calculation we do to compute attention.

First, the input tokens are passed through the linear layers W_q, W_k, and W_v,
which produce the transformed Query (Q), Key (K), and Value (V).

Here, "transformed" means the outputs of W_q, W_k, and W_v.
Then we calculate the dot product between the transformed Query and the transformed Keys.
This dot product tells us how much each key token is related to the query token.

After that, we scale the result by dividing it with √d_k (dimension of the key),
so the values do not become too large and training remains stable.

Next, we apply the softmax function to convert these scores into probabilities.
These probabilities represent how much attention (importance) each key token gets.
Finally, these attention weights are multiplied with the transformed Values (V),
and summed together to produce the final attention output.

This means each value contributes according to how relevant its key is to the query.
Query asks what I am looking for,
Key tells what each token contains,
Value gives the actual information,
Attention decides how much value to take from each token.
"""
    def scaled_dot_product_attention(self ,Q , K , V , mask=None):
      """ 
      Here, torch.matmul is used to multiply two matrices. (I advise to see the formula of attention score calculation in the Research paper.)
The first matrix is the transformed Query (Q),
and the second matrix is the transformed Key (K), but transposed on the last two dimensions.

This multiplication calculates the dot product between each query token
and all key tokens, producing the attention scores.

Then we divide the result by the square root of d_k (the dimension of the key),
so that the values do not become too large before passing through softmax.
If the values are too large, softmax can become unstable.
d_k = dimension of the key (and query) vector per attention head
Q and K have shape (batch, heads, seq_len, d_k), and their dot product produces attention scores (batch, heads, seq_len, seq_len), scaled by √dₖ for numerical stability.

important =  attention scores are calculated per query token. first query token->with all key tokens, second query token-> with all key tokens.and so on ......
one query token stores how much attention it gives to each key token
"""
        attn_scores = torch.matmul(Q , K.transpose(-2, -1))/ math.sqrt(self.d_k)
        

        """Mask will be the src that help to ignore padding value or be the tgt mask in which the previous token do not see the future values. 
    Apply the src (or tgt) mask if it is provided.
The mask assigns a very large negative value (−1e9) to the positions
that should be ignored during attention calculation.

These large negative values are effectively ignored by the softmax,
because softmax converts them into values very close to zero.

The masked_fill function replaces the attention scores at positions
where the mask is 0 with −1e9, ensuring those positions receive
no attention weight.
"""
        if mask is not None:
            attn_scores =  attn_scores.masked_fill(mask==0 , value = -1e9)

""" 
Now we apply softmax on the last dimension of attn_scores, which has the shape (batch, heads, seq_len, seq_len).

This produces attn_probs, which are the attention weights.Each value in attn_probs represents how much importance
a query token gives to each key token.
"""
        attn_probs = nn.Softmax(dim=-1)(attn_scores)

        """ 
        We gain the weights of each query token. Now we multiply the attn_probs with the value and gain the weighted sum of each query token. I thing you got confuse on the name of query token ?yes the query token.
Yes, attention scores are calculated for each query token.
Each query token is multiplied with all key tokens using dot product.
As a result, for one query token, we get attention scores with all key tokens.
After applying softmax, these scores become attention probabilities (weights).
So each query token has its own set of attention weights over all key tokens.

Then these attention weights of each query token are multiplied with all value tokens,
and summed together to produce the final output vector for that query token.And that called the weighted sum matrix for each query token.Weighted sum is explained well in the Document.

This process is repeated for all query tokens in the sequence.    
        """
        output = torch.matmul(attn_probs , V)
        return output 
    
    """ 
 The "split heads" method splits the token embedding vector across multiple attention heads.
It is done by reshaping the input tensor.
The input tensor has the shape: (batch_size, seq_len, d_model).
Using the view (or reshape) function, we divide the d_model dimension across all heads,
so the new shape becomes: (batch_size, num_heads, seq_len, d_k), 
where d_k = d_model / num_heads.
Important =Reshaping: No data is lost; it just reorganizes the vector across heads.
    """
    def split_heads(self ,x):
        # reshape the input tensor to separate heads
        
        batch_size , seq_len , d_model = x.size()
        return x.view(batch_size ,seq_len ,self.num_heads , self.d_k).transpose(1,2)
    """
    The combine_heads method takes the output of multi-head attention
which has shape: (batch_size, num_heads, seq_len, d_k)

It transposes and reshapes the tensor to combine all heads back
into a single embedding of size d_model for each token.

After this operation, the shape becomes: (batch_size, seq_len, d_model)
so that the output can be passed to the next layer in the Transformer.

I hope the contiguous method is known by you why is it applied.I have explained it  previously somewhere.
    """
    def combine_heads(self,x):
        # reshape the tensor to combine heads, combine the heads back to original d_model
        batch_size , _,seq_len  , d_k = x.size()
        return x.transpose(1,2).contiguous().view(batch_size , seq_len , self.d_model)
    
   """ 
We pass the Q, K, V values of the input tokens. 
These are first transformed by the linear layers and then split into multiple heads.

For each head, the attention for every query token with all key tokens is calculated,
including the scaling, masking, and softmax — all steps of scaled_dot_product_attention.

After calculating attention for all heads, the outputs are concatenated back together.
Finally, the combined output for each query token is passed through the output layer (W_o),
which learns the patterns across all heads and produces the final output.

   """
    def forward(self , Q , K , V , mask=None):
        # apply linear transformations and split the heads
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))       
        V = self.split_heads(self.W_v(V))
        # calculate the scaled dot product attention
        attn_output = self.scaled_dot_product_attention(Q , K , V , mask)
        # combine the heads and apply the final linear transformation   
        attn_output = self.combine_heads(attn_output)
        output = self.W_o(attn_output)
        return output





