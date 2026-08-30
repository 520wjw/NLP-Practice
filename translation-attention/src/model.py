import torch
from torch import nn

import config

class Attention(nn.Module):
      """
      注意力机制模块：计算当前 decoder 状态与 encoder 输出的注意力上下文向量。
      """

      def forward(self, decoder_hidden, encoder_outputs):
            """
            计算注意力权重并加权求和生成上下文向量。

            :param decoder_hidden: 当前时间步解码器的隐藏状态 (1, batch_size, decoder_hidden_dim)
            :param encoder_outputs: 编码器所有时间步输出 (batch_size, seq_len, decoder_hidden_dim)
            :return: 上下文向量 (batch_size, 1, decoder_hidden_dim)
            """
            # 计算注意力分数
            attention_scores = torch.bmm(
                  decoder_hidden.transpose(0, 1),   # (batch_size, 1, hidden_dim)
                  encoder_outputs.transpose(1, 2)   # (batch_size, hidden_dim, seq_len)
            )
            attention_weights = torch.softmax(attention_scores, dim=2)   # (batch_size, 1, seq_len)

            # 加权求和，得到上下文向量
            context_vector = torch.bmm(attention_weights, encoder_outputs)   # (batch_size, 1, hidden_dim)

            return context_vector

class TranslationEncoder(nn.Module):
      """
      翻译模型编码器，基于双向 GRU。
      """

      def __init__(self, vocab_size, padding_index):
            """
            初始化编码器。

            :param vocab_size: 词表大小。
            :param padding_index: padding token 的索引。
            """
            super().__init__()
            # 嵌入层：将 token 索引映射为稠密向量
            self.embedding = nn.Embedding(
                  num_embeddings=vocab_size,
                  embedding_dim=config.EMBEDDING_DIM,
                  padding_idx=padding_index
            )
            # 双向 GRU
            self.rnn = nn.GRU(
                  input_size=config.EMBEDDING_DIM,
                  hidden_size=config.ENCODER_HIDDEN_DIM,
                  num_layers=config.ENCODER_LAYERS,
                  batch_first=True,
                  bidirectional=True
            )

      def forward(self, src):
            """
            前向传播。

            :param src: 输入张量，形状 (batch_size, seq_len)。
            :return: (输出张量, 最终隐藏状态)。
            """
            embedded = self.embedding(src)   # (batch_size, seq_len, embedding_dim)
            output, hidden = self.rnn(embedded)
            return output, hidden

class TranslationDecoder(nn.Module):
      """
      翻译模型解码器，基于单向 GRU + Attention。
      """

      def __init__(self, vocab_size, padding_index):
            """
            初始化解码器。

            :param vocab_size: 词表大小。
            :param padding_index: padding token 的索引。
            """
            super().__init__()
            # 嵌入层
            self.embedding = nn.Embedding(
                  num_embeddings=vocab_size,
                  embedding_dim=config.EMBEDDING_DIM,
                  padding_idx=padding_index
            )
            # GRU
            self.rnn = nn.GRU(
                  input_size=config.EMBEDDING_DIM,
                  hidden_size=config.DECODER_HIDDEN_DIM,
                  batch_first=True
            )
            # 线性层：映射到词表概率分布
            self.linear = nn.Linear(
                  in_features=2*config.DECODER_HIDDEN_DIM,
                  out_features=vocab_size
            )
            self.attention = Attention()

      def forward(self, tgt, hidden, encoder_outputs):
            """
            前向传播。

            :param tgt: 输入张量，形状 (batch_size, 1)。
            :param hidden: 隐藏状态张量，形状 (1, batch_size, hidden_dim)。
            :return: (输出张量, 新的隐藏状态)。
            """
            embedded = self.embedding(tgt)   # (batch_size, 1, embedding_dim)
            output, hidden = self.rnn(embedded, hidden)   # output: (batch_size, 1, hidden_dim)
            context_vector = self.attention(hidden, encoder_outputs)  # (batch_size, 1, hidden_dim)
            combined = torch.cat((output, context_vector), dim=2)  # 拼接当前输出和上下文向量
            output = self.linear(combined)   # (batch_size, 1, vocab_size)
            return output, hidden

if __name__ == '__main__':
      encoder = TranslationEncoder(vocab_size=10000, padding_index=0)
      dummy_encoder_input = torch.randint(low=0, high=10000, size=(config.BATCH_SIZE, config.SEQ_LEN))

      print('-' * 100)

      decoder = TranslationDecoder(vocab_size=10000, padding_index=0)
      dummy_decoder_input = torch.randint(low=0, high=10000, size=(config.BATCH_SIZE, 1))
      dummy_decoder_hidden = torch.randn(size=(1, config.BATCH_SIZE, config.DECODER_HIDDEN_DIM))
      dummy_decoder_outputs = torch.randint(size=(config.BATCH_SIZE, config.SEQ_LEN, config.DECODER_HIDDEN_DIM))