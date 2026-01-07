import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModlelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32 # Number of heads for the queries
    n_kv_heads: Optional[int = None] # Number of head for the K and V
    vocab_size : int = -1 # This will be set when we load the tokenizer
    multiple_of: int = 256
    ffn_dim_multiplier : Optional[float] = None
    norm_eps: float = 1e-5

    # Neede for KV cache
    max_batch_size : int = 32
    max_seq_length : int = 2048

    device: str = None


def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, device:str, theta: float = 10000.0):

    assert head_dim % 2 == 0, "Dimension must be divisible by 2"

    # Build theta parameters
    # According to the formula theta_i = 10000 ^ (-2(i-1)/dim) for i = [1,2,3,....dim/2]
    # Shape: (Head_Dim / 2)

    theta_numerator = torch.arange(0,head_dim,2).float()
    theta = 1.0 / (theta ** (theta_numerator / head_dim)).to(device)

    # Construct the positions (the "m" parameter )
    m = torch.arange(seq_len,device=device)

    # Multiply each theta by each position using the outer product
    # Shape: (seq_len) outer_product* (head_dim / 2) -> (seq-lem,head_dim/2)
    freqs = torch.outer(m,theta).float()
    # We can computer the complex numbers in the polar form c = R * exp(i * m * theta), where R=1 as follows:
    # (seq_len,head_dim/2) -> (seq_len,head_dim/2)

    freq_complex = torch.polar(torch.ones_like(freqs),freqs) 

    return freq_complex 

def apply_rotary_embeddings(x: torch.Tensor, freq_complex: torch.Tensor, device:str):
    # (batch_size, seq_len,h,head_dim)

    x_complex = torch.view_as_comples(x.float().reshape(*x.shape[:-1],-1,2))
    # (seq_len,head_dim/2) -> (1,seq_len,1,head_dim/2)
    freqs_complex = freq_complex.unsqueeze(0).unsqueeze(2)

    # (batch_size,seq_len,h,head_dim/2) * (1,seq_len,1,head_dim/2) = (batch_size,seq_len,h,head_dim / 2)
    x_rotated = x_complex * freqs_complex

    # (batch_size, seq_len,h,head_dim/2) -> (batch_size,seq_len,h, head_dim/2,2)
    x_out = torch.view_as_real(x_rotated)
     
    # (batch_size.seq_len,h,head_dim/2,2) -> (batch_size,seq_len,h,head_dim)
    x_out = x_out.reshape(*x.shape)

    return x_out.type_as(x).to(device)

class RMSNorm(nn.Module):
    def __init__(self,dim:int,eps:float = 1e-6):
        super().__init__()

        self.eps = eps

        # The gamma parameter
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self,x: torch.Tensor):
        # (batch_size,seq_len,dim) * (batch_size,seq_len,1) = (batch_size,seq_len,dim)
        # rsqrt: 1/ sqrt(x)
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True) + self.eps)
    

    def forward(self,x:torch.Tensor):
        # (dim) * (batch_size,seq_length,dim) = (batch_size,seq_len,dim)
        return self.weight * self._norm(x.float()).type_as(x)


class EncoderBlock(nn.Module):

    def __init__(self,args:ModlelArgs):
        super().__init__()

        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads


        self.attention = SelfAttention(args)
        self.feed_forward = FeedForward(args)

        # Normalization BEFORe the self attention
        self.attention_norm = RMSNorm(args.dim,eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim,eps=args.norm_eps)

    def forward(self,x: torch.Tensor,start_pos:int,freqs_complex:torch.Tensor):
        # (batch_size,seq_len,dim) + (batch_size,seq_len,dim) -> (batch_size,seq_len,dim)
        h = x + self.attention.forward(self.attention_norm(x),start_pos,freq_complex)
        out = h + self.feed_forward.forward(self.ffn_norm(h)) 


class Transformer(nn.Module):
      
    def __init__(self, args: ModlelArgs) -> None:
        super().__init__()

        assert args.vocab_size != -1, "Vocab must be set"

        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        self.tok_embeddings = nn.Embedding(self.vocab_size,args.dim)

        self.layers = nn.ModuleList()

        for _ in range(args.n_layers):
            self.layers.append(EncoderBlock(args))

        self.norm = RMSNorm(args.dim,eps = args.norm_eps)
        self.output = nn.Linear(args.dim,self.vocab_size,bias=False)

        self.freqs_complex = precompute_theta_pos_frequencies(self.args.dim // self.args.n_heads, self.args.max_seq_length * 2,device=self.args.device)
    
    def forward(self,tokens:torch.Tensor,start_pos: int):
        # ( batch_size, seq_len)
        batch_size,seq_len = tokens.shape

        assert seq_len == 1, "Only one token at a time can be processed"

        # ( batch_size, seq_len) -> (batch_size,seq_len,dim)

        h = self.tok_embeddings(tokens)

        # Retriece the pairs (m,theta) corresponding to the positions [start_pos,start_pos + seq_len]

        freqs_complex = self.freqs_complex[start_pos:start_pos + seq_len]


        for layer in self.layers:
            h = layer(h,start_pos,freqs_complex)
        
        h = self.norm(h)
        output = self.output(h).float()

        return output

    