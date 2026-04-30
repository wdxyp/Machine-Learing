# coding ='utf-8'

import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# 设置随机种子，确保结果可复现
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# 1. 超参数设置与数据集构造
vocab_size = 50         # 词汇表大小（包括<BOS>和<EOS>）
d_model = 32            # 词向量及隐藏层维度
nhead = 4               # 注意力头数
num_encoder_layers = 3  # 编码器堆叠层数
num_decoder_layers = 3  # 解码器堆叠层数
dim_feedforward = 64    # 前馈网络隐藏层维度
dropout = 0.1           # dropout 概率
seq_length = 10         # 输入序列长度
batch_size = 32         # 批次大小
num_batches = 200       # 总批次数（控制训练样本数量）
num_epochs = 20         # 训练轮数
learning_rate = 0.001   # 学习率

# 特殊标记
BOS_token = 0   # 开始标记
EOS_token = 1   # 结束标记

def generate_sample(seq_length):
    """生成一个样本，输入为随机整数序列，目标为该序列的逆序并加上<BOS>和<EOS>标记。"""
    # 随机生成序列（取值范围 2 到 vocab_size-1）
    seq = [random.randint(2,vocab_size-1) for _ in range(seq_length)]
    # 目标序列：在翻转后的序列前后添加特殊标记
    tgt = [BOS_token] + list(reversed(seq)) + [EOS_token]
    return seq, tgt

def generate_batch(batch_size,seq_length):
    src_batch, tgt_batch = [], []
    for _ in range(batch_size):
        src,tgt = generate_sample(seq_length)
        src_batch.append(src)
        tgt_batch.append(tgt)
    # 转换为 tensor，并转置以适应 Transformer (seq_len, batch_size)
    src_tensor = torch.tensor(src_batch, dtype=torch.long).transpose(0,1)
    tgt_tensor = torch.tensor(tgt_batch, dtype=torch.long).transpose(0,1)
    return src_tensor, tgt_tensor

# 2. 位置编码模块
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        """
        实现正弦-余弦位置编码，给定最大长度 max_len 和词嵌入维度 d_model
        """
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model,2).float() * (-math.log(10000.0) / d_model))
        # 按照公式：PE(pos, 2i) = sin(pos/10000^(2i/d_model))
        pe[:,0::2] = torch.sin(position * div_term)
        # PE(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        pe[:,1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        参数 x 的形状应为 (seq_len, batch_size, d_model)
        """
        x=x + self.pe[:x.size(0)] # type: ignore[attr-defined]
        return x

# 3. 自定义编码器层（返回注意力权重）
class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=64, dropout=0.1):
        super(CustomTransformerEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # 自注意力计算，同时返回注意力权重
        attn_output, attn_weights = self.self_attn(src,src,src,
                                                  attn_mask=src_mask,
                                                  key_padding_mask=src_key_padding_mask,
                                                  need_weights=True)
        src2 = self.dropout1(attn_output)
        src = self.norm1(src + src2)
        # 前馈网络部分
        ff_output = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src2 = self.dropout2(ff_output)
        src = self.norm2(src + src2)
        return src, attn_weights    # 返回当前层输出及注意力权重

# 4. Transformer 模型构建（编码器-解码器结构）
class CustomTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, nhead,
                num_encoder_layers, num_decoder_layers, dim_feedforward, dropout=0.1):
        super(CustomTransformer, self).__init__()
        self.d_model = d_model

        # 词嵌入层
        self.src_tok_emb = nn.Embedding(src_vocab_size, d_model)
        self.tgt_tok_emb = nn.Embedding(tgt_vocab_size, d_model)
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model)

        # 编码器堆叠层
        self.encoder_layers = nn.ModuleList(
            [CustomTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_encoder_layers)]
        )

        # 解码器使用 PyTorch 内置的层
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)

        # 输出层，将解码器输出映射至词汇表
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def encode(self, src, src_mask=None):
        # src: (seq_len, batch_size)
        src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)  # 缩放嵌入
        src_emb = self.positional_encoding(src_emb)                # 加入位置编码
        attn_weights_all = []  # 保存所有编码器层的注意力权重
        for layer in self.encoder_layers:
            src_emb, attn_weights = layer(src_emb, src_mask)
            attn_weights_all.append(attn_weights.detach().cpu().numpy())
        return src_emb, attn_weights_all

    def decode(self, tgt, memory, tgt_mask=None):
        # tgt: (tgt_seq_len, batch_size)
        tgt_emb = self.tgt_tok_emb(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.positional_encoding(tgt_emb)
        output = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
        return output

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        memory, attn_weights_all = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, memory, tgt_mask)
        output = self.fc_out(decoder_output)
        return output, attn_weights_all

# 5. 构造模型、损失函数与优化器
model = CustomTransformer(src_vocab_size=vocab_size,
                          tgt_vocab_size=vocab_size,
                          d_model=d_model,
                          nhead=nhead,
                          num_encoder_layers=num_encoder_layers,
                          num_decoder_layers=num_decoder_layers,
                          dim_feedforward=dim_feedforward,
                          dropout=dropout)

criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略填充标记
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 6. 模型训练
loss_history = []
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    for _ in range(num_batches):
        src, tgt = generate_batch(batch_size, seq_length)
        # 对于解码器，输入为目标序列去掉最后一个标记，输出为目标序列去掉第一个标记（实现 teacher forcing）
        tgt_input = tgt[:-1, :]
        tgt_out = tgt[1:, :]

        optimizer.zero_grad()
        output, _ = model(src, tgt_input)
        # 输出形状: (tgt_seq_len, batch_size, vocab_size)
        output_dim = output.shape[-1]
        output = output.view(-1, output_dim)
        tgt_out = tgt_out.contiguous().view(-1)
        loss = criterion(output, tgt_out)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    avg_loss = epoch_loss / num_batches
    loss_history.append(avg_loss)
    print(f"Epoch: {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# 7. 模型评估：选取一个样本并获取编码器注意力权重
model.eval()
src_sample, tgt_sample = generate_batch(1, seq_length)  # 单个样本
# 构造解码器输入：只使用 <BOS> 作为初始输入
tgt_input_sample = tgt_sample[:-1, :]  # 不同于训练，这里仅作展示
with torch.no_grad():
    output_sample, attn_weights_all = model(src_sample, tgt_input_sample)
# 注意力权重 attn_weights_all 是一个列表，每一项对应一层编码器自注意力的权重，形状为 (batch_size, seq_len, seq_len)

# 8. 可视化函数
def plot_training_loss(loss_history):
    """
    图 1：训练过程中损失值随轮次的变化曲线
    说明：该图展示了模型在训练过程中损失值（Loss）的下降趋势，反映了模型逐步拟合数据的效果。图中曲线配色鲜艳，
    直观地显示了训练稳定性和收敛速度。
    """
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(loss_history)+1), loss_history, marker='o', linestyle='-', color='magenta', linewidth=2)
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Loss", fontsize=14)
    plt.title("Training Loss Curve", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

def plot_attention_heatmap(attn_weights, layer= -1):
    """
    图 2：展示编码器某一层自注意力权重的热力图
    说明：通过热力图可以观察到模型在处理输入序列时，不同位置之间的关注程度。横纵坐标分别表示输入序列的位置，
    热度颜色越深表示注意力越集中。该图有助于理解模型如何捕捉长距离依赖和序列内部关系。
    """
    # 选择最后一层的注意力权重（形状：[batch, seq_len, seq_len]）
    attn = attn_weights[layer][0]  # 选取 batch 中第一个样本
    plt.figure(figsize=(6,5))
    plt.imshow(attn, cmap='plasma', interpolation='nearest')
    plt.colorbar()
    plt.xlabel("Input Sequence Position", fontsize=12)
    plt.ylabel("Input Sequence Position", fontsize=12)
    plt.title(f"Attention Heatmap (Layer {layer+1})", fontsize=14)
    plt.xticks(ticks=range(seq_length), labels=range(1, seq_length+1)) # type: ignore[attr-defined]
    plt.yticks(ticks=range(seq_length), labels=range(1, seq_length+1)) # type: ignore[attr-defined]
    plt.tight_layout()
    plt.show()

def plot_positional_encoding(d_model, max_len=100):
    """
    图 3：展示位置编码中不同维度正弦余弦波形的变化曲线
    说明：该图直观显示了 Transformer 模型中位置编码的计算方式，不同颜色曲线代表不同维度的编码值随位置变化的趋势，
    说明模型如何将位置信息引入到输入嵌入中，从而帮助模型捕捉序列顺序信息。
    """
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    pe = pe.numpy()

    plt.figure(figsize=(10,6))
    for i in range(min(8, d_model)): # 仅展示前8个维度
        plt.plot(np.arange(max_len), pe[:, i], label=f"Dim {i}", linewidth=2)
    plt.xlabel("Position", fontsize=14)
    plt.ylabel("Positional Encoding Value", fontsize=14)
    plt.title("Positional Encoding Visualization", fontsize=16)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_prediction_vs_groundtruth(model, src, tgt):
    """
    图 4：展示样本输入、真实目标与模型预测输出的对比
    说明：该图将一个样本的源序列、目标序列（翻转后的真实结果）和模型生成的预测结果进行对比，
    直观展示模型的预测效果和误差情况。
    """
    model.eval()
    # 初始解码器输入为 <BOS>
    tgt_input = torch.tensor([[BOS_token]], dtype=torch.long)
    max_tgt_len = tgt.size(0)
    generated = [BOS_token]
    with torch.no_grad():
        memory, _ = model.encode(src)
        for i in range(max_tgt_len - 1):
            tgt_in = torch.tensor(generated, dtype=torch.long).unsqueeze(1)
            tgt_out = model.decode(tgt_in, memory)
            output = model.fc_out(tgt_out)
            next_token = output.argmax(dim=-1)[-1, 0].item()
            generated.append(next_token)
            if next_token == EOS_token:
                break

    # 将 tensor 转换为列表，去掉 <BOS> 和 <EOS> 便于显示
    src_seq = src.squeeze(1).tolist()
    tgt_seq = tgt.squeeze(1).tolist()[1:-1]  # 去除 <BOS> 和 <EOS>
    pred_seq = generated[1:-1] if EOS_token in generated else generated[1:]

    # 取三个序列的最小长度
    common_len = min(len(src_seq), len(tgt_seq), len(pred_seq))
    src_seq = src_seq[:common_len]
    tgt_seq = tgt_seq[:common_len]
    pred_seq = pred_seq[:common_len]

    index = np.arange(common_len)
    width = 0.25
    plt.figure(figsize=(10, 4))
    plt.bar(index - width, src_seq, width=width, color='cyan', label='Input Sequence')
    plt.bar(index, tgt_seq, width=width, color='lime', label='Target (Reversed)')
    plt.bar(index + width, pred_seq, width=width, color='orange', label='Prediction')
    plt.xlabel("Position", fontsize=14)
    plt.ylabel("Token ID", fontsize=14)
    plt.title("Comparison: Input vs. Target vs. Prediction", fontsize=16)
    plt.xticks(index, labels=[str(i + 1) for i in index])
    plt.legend()
    plt.tight_layout()
    plt.show()


# 9. 绘制各数据分析图形
# 图 1：训练损失曲线
plot_training_loss(loss_history)

# 图 2：编码器最后一层自注意力权重热力图
plot_attention_heatmap(attn_weights_all, layer=-1)

# 图 3：位置编码的正弦余弦波曲线
plot_positional_encoding(d_model, max_len=100)

# 图 4：样本输入、目标序列与模型预测对比图
plot_prediction_vs_groundtruth(model,src_sample,tgt_sample)
