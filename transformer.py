import torch
import torch.nn as nn
import math



# 基础组件 1
class InputEmbedding(nn.Module):
    """批量计算token序列的词向量"""

    def __init__(self, ebd_dim: int, vocab_size: int) -> None:
        """
        ebd_dim: 嵌入向量维数
        vocab_size: 词表大小
        """
        super().__init__()
        self.ebd_dim = ebd_dim
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, ebd_dim)


    def forward(self, batch_tokens):
        """
        batch_tokens: 批量token序列
        """
        # (batch_size, seq_len) ----> (batch_size, seq_len, ebd_dim)
        # 乘以sqrt(self.ebd_dim)：让嵌入向量的量级和位置编码的量级匹配
        return self.embedding(batch_tokens) * math.sqrt(self.ebd_dim)



# 基础组件 2
class PositionalEncoding(nn.Module):
    """批量计算加上位置编码信息的词向量"""

    def __init__(self, ebd_dim: int, seq_len: int, dropout: float) -> None:
        """
        ebd_dim: 词向量维数
        seq_len: 所有样本的最大token序列长度
        dropout: dropout的概率
        """
        super().__init__()
        self.ebd_dim = ebd_dim
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        
        # 创建一个位置编码[0, 1, 2, 3] ----> [[0], [1], [2], [3]], (seq_len,) ----> (seq_len, 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        # 计算分母
        div_term = torch.pow(10000.0, -torch.arange(0, ebd_dim, 2, dtype=torch.float) / ebd_dim)
        # 计算token序列位置编码(seq_len, ebd_dim)
        pos_ebds = torch.zeros(seq_len, ebd_dim)
        pos_ebds[:, 0::2] = torch.sin(position * div_term)
        pos_ebds[:, 1::2] = torch.cos(position * div_term)
        # 增加batch维度
        pos_ebds = pos_ebds.unsqueeze(0)
        # 注册为 buffer：它会随模型移动到 GPU，但不是可训练参数
        self.register_buffer("pos_ebds", pos_ebds)


    def forward(self, batch_ebds):
        """
        batch_ebds: 批量词向量序列
        """
        batch_ebds = batch_ebds + (self.pos_ebds[:, :batch_ebds.shape[1], :]).requires_grad_(False)
        return self.dropout(batch_ebds)



# 基础组件 3
class MultiHeadAttentionBlock(nn.Module):
    """多头注意力模块：
    可同时用作(掩码)自注意力模块和交叉注意力模块
    """

    def __init__(self, ebd_dim: int, h_num: int, dropout: float) -> None:
        """
        ebd_dim: 模块输入向量的维数（==词向量维数）
        h_num: 注意力头的个数
        dropout: dropout概率
        """
        super().__init__()
        assert ebd_dim % h_num == 0, "ebd_dim 不能被 h_num 整除"
        self.ebd_dim = ebd_dim
        self.h_num = h_num
        self.dropout = nn.Dropout(dropout)

        self.h_dim = ebd_dim // h_num # 每个注意力头的输出特征维数
        self.w_q = nn.Linear(ebd_dim, ebd_dim, bias=False) # Q运算矩阵权重Wq
        self.w_k = nn.Linear(ebd_dim, ebd_dim, bias=False) # K运算矩阵权重Wk
        self.w_v = nn.Linear(ebd_dim, ebd_dim, bias=False) # V运算矩阵权重Wv
        self.w_o = nn.Linear(ebd_dim, ebd_dim, bias=False) # 多注意力头输出合并后的线性输出层


    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        """
        query: 批量Q向量序列(batch_size, h_num, seq_len, h_dim)
        key: 批量K向量序列，shape同上
        value: 批量V向量序列, shape同上
        mask: src_mask(batch_size, 1, 1, seq_len)，tgt_mask(batch_size, 1, seq_len, seq_len)
        """
        h_dim = query.shape[-1]
        # (batch_size, h_num, seq_len, h_dim) @ (batch_size, h_num, h_dim, seq_len)
        # ----> (batch_size, h_num, seq_len, seq_len)
        # 注意不是除以sqrt(ebd_dim)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(h_dim)

        if mask is not None:
            # 用 -inf 而非 -1e9：AMP 下 attention_scores 是 fp16，-1e9 会溢出（fp16 上限约 65504）
            attention_scores.masked_fill_(mask==0, float("-inf"))
        attention_scores = attention_scores.softmax(dim=-1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        # (batch_size, h_num, seq_len, seq_len) @ (batch_size, h_num, seq_len, h_dim)
        # ----> (batch_size, h_num, seq_len, h_dim)
        return (attention_scores @ value), attention_scores


    def forward(self, q, k, v, mask):
        """
        当用作自注意力模块时：q、k、v指向同一个内容，即自注意力模块的输入
        当用作交叉注意力模块时：q来自解码器，k、v来自编码器
        mask: <pad> token掩码 或 因果掩码
        """
        # 计算Q、K、V: (batch_size, seq_len, ebd_dim)
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        # 按注意力头进行拆分
        # (batch_size, seq_len, ebd_dim) --> (batch_size, seq_len, h_num, h_dim)
        # --> (batch_size, h_num, seq_len, h_dim)
        query = query.view(query.shape[0], query.shape[1], self.h_num, self.h_dim).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h_num, self.h_dim).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h_num, self.h_dim).transpose(1, 2)

        # 计算注意力
        output, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)
        # 多头合并
        # (batch_size, h_num, seq_len, h_dim) --> (batch_size, seq_len, h_num, h_dim)
        # --> (batch_size, seq_len, ebd_dim)
        output = output.transpose(1, 2).contiguous().view(output.shape[0], -1, self.h_num * self.h_dim)

        return self.w_o(output) # 线性输出层



# 基础组件 4
class LayerNormalization(nn.Module):
    """层归一化"""

    def __init__(self, ebd_dim: int, epsilon: float = 10 ** -6) -> None:
        """
        ebd_dim：层归一化向量的维度
        epsilon: 防止除0
        """
        super().__init__()
        # 可学习参数
        self.epsilon = epsilon
        self.gamma = nn.Parameter(torch.ones(ebd_dim))
        self.beta = nn.Parameter(torch.zeros(ebd_dim))


    def forward(self, input):
        # shape of input: (batch_size, seq_len, ebd_dim)
        mean = input.mean(dim=-1, keepdim=True) # (batch_size, seq_len, 1)
        std = input.std(dim=-1, keepdim=True) # (batch_size, seq_len, 1)

        return (input - mean) * self.gamma / (std + self.epsilon) + self.beta



# 基础组件 5
class FeedForwardBlock(nn.Module):
    """前馈神经网络"""

    def __init__(self, ebd_dim: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(ebd_dim, ffn_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn_dim, ebd_dim)


    def forward(self, input):
        return self.linear2(self.dropout(torch.relu(self.linear1(input))))



# 基础组件 6
class ResidualConnection(nn.Module):
    """残差连接"""

    def __init__(self, ebd_dim: int, dropout: float) -> None:
        """
        ebd_dim: 层归一化向量的维数
        dropout: dropout概率
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(ebd_dim)


    def forward(self, input, sublayer):
        """Pre-LN结构"""
        return input + self.dropout(sublayer(self.norm(input)))



# 编码器单元
class EncoderBlock(nn.Module):


    def __init__(self, ebd_dim: int, self_attention_block: MultiHeadAttentionBlock,
                 feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        super().__init__()
        # <pad> token掩码多头自注意力模块
        self.self_attention_block = self_attention_block
        # 前馈神经网络
        self.feed_forward_block = feed_forward_block
        # 残差连接
        self.residual_connections = nn.ModuleList([ResidualConnection(ebd_dim, dropout) for _ in range(2)])


    def forward(self, input, src_mask):
        # 第一个残差连接，包裹<pad> token掩码多头自注意力模块
        input = self.residual_connections[0](input, lambda input: self.self_attention_block(input, input, input, src_mask))
        # 第二个残差连接，包裹前馈神经网络
        input = self.residual_connections[1](input, self.feed_forward_block)
        return input



# 编码器
class Encoder(nn.Module):


    def __init__(self, ebd_dim: int, layers: nn.ModuleList):
        super().__init__()
        # EncoderBlock的List
        self.layers = layers
        self.norm = LayerNormalization(ebd_dim)


    def forward(self, input, src_mask):
        for layer in self.layers:
            input = layer(input, src_mask)
        return self.norm(input)



# 解码器单元
class DecoderBlock(nn.Module):


    def __init__(self, ebd_dim: int, self_attention_block: MultiHeadAttentionBlock,
                 cross_attention_block: MultiHeadAttentionBlock,
                 feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        super().__init__()
        # 因果掩码多头自注意力模块
        self.self_attention_block = self_attention_block
        # <pad> token掩码多头交叉注意力模块
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(ebd_dim, dropout) for _ in range(3)])


    def forward(self, input, encoder_output, src_mask, tgt_mask):
        # 第一个残差连接，包裹因果掩码多头自注意力模块
        input = self.residual_connections[0](input, lambda input: self.self_attention_block(input, input, input, tgt_mask))
        # 第二个残差连接，包裹<pad> token掩码多头交叉注意力模块
        input = self.residual_connections[1](input, lambda input: self.cross_attention_block(input, encoder_output, encoder_output, src_mask))
        # 第三个残差连接，包裹前馈神经网络
        input = self.residual_connections[2](input, self.feed_forward_block)
        return input



# 解码器
class Decoder(nn.Module):


    def __init__(self, ebd_dim, layers: nn.ModuleList) -> None:
        super().__init__()
        # DecoderBlock的List
        self.layers = layers
        self.norm = LayerNormalization(ebd_dim)


    def forward(self, input, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            input = layer(input, encoder_output, src_mask, tgt_mask)
        return self.norm(input)



# 映射层
class ProjectionLayer(nn.Module):


    def __init__(self, ebd_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(ebd_dim, vocab_size)


    def forward(self, input):
        return self.proj(input)



class Transformer(nn.Module):
    """组装各个小模块"""

    def __init__(self, encoder: Encoder, decoder: Decoder,
                 src_embed: InputEmbedding, tgt_embed: InputEmbedding,
                 src_pos: PositionalEncoding, tgt_pos: PositionalEncoding,
                 projection_layer: ProjectionLayer) -> None:
        """
        encoder: 编码器模块
        decoder: 解码器模块
        src_embed: InputEmbedding模块
        tgt_embed: InputEmbedding模块
        src_pos: 位置编码模块
        tgt_pos: 位置编码模块
        projection_layer: 最后的映射层
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer


    def encode(self, src, src_mask):
        """
        src: 批量原文token序列
        src_mask: <pad> token掩码
        """
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)


    def decode(self, encoder_output: torch.Tensor, src_mask: torch.Tensor,
               tgt: torch.Tensor, tgt_mask: torch.Tensor):
        """
        encoder_output: 编码器输出
        src_mask: 解码器多头交叉注意力模块的<pad> token掩码
        tgt: 批量译文token序列
        tgt_mask: 解码器多头自注意力模块的因果掩码
        """
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)


    def project(self, input):
        return self.projection_layer(input)



def build_transformer(
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_seq_len: int,
        tgt_seq_len: int,
        ebd_dim: int = 512,
        N: int = 6,
        h_num: int = 8,
        dropout: float = 0.1,
        ffn_dim: int = 2048
):
    """
    N: 编解码器拥有的编解码单元的个数
    """
    # Embedding层
    src_embed = InputEmbedding(ebd_dim, src_vocab_size)
    tgt_embed = InputEmbedding(ebd_dim, tgt_vocab_size)

    # 位置编码层
    src_pos = PositionalEncoding(ebd_dim, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(ebd_dim, tgt_seq_len, dropout)

    # Nx 编码器模块
    encoder_blocks = []
    for _ in range(N):
        self_attention_block = MultiHeadAttentionBlock(ebd_dim, h_num, dropout)
        feed_forward_block = FeedForwardBlock(ebd_dim ,ffn_dim, dropout)
        encoder_block = EncoderBlock(ebd_dim, self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    # Nx 解码器模块
    decoder_blocks = []
    for _ in range(N):
        self_attention_block = MultiHeadAttentionBlock(ebd_dim, h_num, dropout)
        cross_attention_block = MultiHeadAttentionBlock(ebd_dim, h_num, dropout)
        feed_forward_block = FeedForwardBlock(ebd_dim ,ffn_dim, dropout)
        decoder_block = DecoderBlock(ebd_dim, self_attention_block, cross_attention_block,
                                     feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    # 编解码器模块
    encoder = Encoder(ebd_dim, nn.ModuleList(encoder_blocks))
    decoder = Decoder(ebd_dim, nn.ModuleList(decoder_blocks))

    # 输出映射层
    projection_layer = ProjectionLayer(ebd_dim, tgt_vocab_size)

    # Transformer
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)

    # 参数初始化
    for p in transformer.parameters():
        if p.dim()  > 1:
            nn.init.xavier_uniform_(p)

    return transformer
