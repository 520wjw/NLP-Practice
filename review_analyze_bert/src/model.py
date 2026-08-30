import torch.nn as nn
from transformers import AutoModel

import config

class ReviewAnalyzeModel(nn.Module):
      def __init__(self, freeze_bert=True):
            super().__init__()

            # 加载本地预训练的 BERT 模型
            self.bert = AutoModel.from_pretrained(config.PRE_TRAINED_DIR / 'bert-base-chinese')

            # 分类器：接收 [CLS] 向量 → 输出二分类的得分
            self.classifier = nn.Linear(self.bert.config.hidden_size, 1)
            # self.classifier 输入: (batch_size, hidden_size)
            # self.classifier 输出: (batch_size, 1)

            # 是否冻结 BERT 参数（只训练分类器部分）
            if freeze_bert:
                  for param in self.bert.parameters():
                        param.requires_grad = False

      # 前向传播过程
      def forward(self, input_ids, attention_mask):
            # input_ids.shape: (batch_size, seq_len)
            # attention_mask.shape: (batch_size, seq_len)

            # BERT 输出是命名元组，包含多个字段,其中last_hidden_state最后一层所有 token 的输出
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            # outputs.last_hidden_state.shape: (batch_size, seq_len, hidden_size)

            # 提取 [CLS] token（第一个位置）的输出向量
            cls_output = outputs.last_hidden_state[:, 0, :]   # cls_output.shape: (batch_size, hidden_size)

            # 通过线性层生成 logits
            logits = self.classifier(cls_output)   # logits.shape: (batch_size, 1)

            return logits.squeeze(-1)   # 返回形状: (batch_size,)