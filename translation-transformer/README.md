# translation-transformer（Transformer 中英翻译）

从零实现的 **Transformer 序列到序列模型** 中英机器翻译，使用贪心解码生成译文，
并以 **BLEU** 评估翻译质量。

## 模型结构

```
编码器：Embedding + 位置编码 → 2 层 TransformerEncoder（4 头注意力，d_model=128）
解码器：Embedding + 位置编码 → 2 层 TransformerDecoder（4 头注意力）→ Linear(vocab)
```

- 关键组件均自实现：多头自注意力（含掩码）、前馈网络、残差连接、LayerNorm、位置编码；
- 编码器可同时看到整句（无掩码），解码器使用因果掩码防止看到未来词；
- 评估指标：`corpus_bleu`（nltk）。

## 目录结构

```
src/
├── process.py     # 数据预处理：cmn 平行语料 → 中/英分词 → 构建词表
├── tokenizer.py   # 中英文分词器（含 sos/eos/pad 特殊标记）
├── dataset.py     # Dataset / DataLoader
├── model.py       # Transformer（自实现）
├── train.py       # 训练（teacher forcing）
├── evaluate.py    # 测试集 BLEU 评估
├── predict.py     # 交互式翻译
└── config.py      # 超参数配置
```

## 使用

```bash
cd src

# 1. 数据预处理（基于 data/raw/cmn.txt 生成词表与训练/测试集）
python process.py

# 2. 训练（保存 models/model.pt）
python train.py

# 3. 评估（输出 BLEU）
python evaluate.py

# 4. 交互式翻译
python predict.py
```

## 配置（config.py）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| DIM_MODEL | 128 | 模型维度（词嵌入/注意力） |
| NUM_HEADS | 4 | 多头注意力头数 |
| NUM_ENCODER_LAYERS | 2 | 编码器层数 |
| NUM_DECODER_LAYERS | 2 | 解码器层数 |
| BATCH_SIZE | 128 | 批大小 |
| SEQ_LEN | 30 | 最大序列长度 |
| LEARNING_RATE | 1e-3 | 学习率 |
| EPOCHS | 30 | 训练轮数 |

## 备注

- 平行语料 `data/raw/cmn.txt`（约 4MB，中英双语）已随仓库提供；
  处理后数据由 `process.py` 生成（`data/processed/` 已被 gitignore 排除）。
- BLEU 评估依赖 `nltk`（见根目录 requirements.txt）。
- 脚本使用 `import config`，请务必在 `src` 目录下运行。