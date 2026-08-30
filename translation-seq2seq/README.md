# translation-seq2seq（基础 Seq2Seq 中英翻译）

基于 **双向 GRU 编码器 + 单向 GRU 解码器**（无注意力机制）的中英机器翻译基线模型，
使用贪心解码生成译文，并以 **BLEU** 评估翻译质量。

## 模型结构

```
编码器：Embedding → 双向 GRU（hidden=512）
解码器：Embedding → GRU（hidden=1024）→ Linear(vocab)
```

- 编码器双向输出的前后向隐藏状态拼接（512×2=1024）作为解码器初始隐藏状态；
- 与 [translation-attention](../translation-attention/) 的区别：**没有注意力机制**，
  解码器只依赖固定大小的上下文向量，长句翻译能力受限，作为基线对照；
- 评估指标：`corpus_bleu`（nltk）。

## 目录结构

```
src/
├── process.py     # 数据预处理：cmn 平行语料 → 中/英分词 → 构建词表
├── tokenizer.py   # 中英文分词器（含 sos/eos/pad 特殊标记）
├── dataset.py     # Dataset / DataLoader
├── model.py       # TranslationEncoder / TranslationDecoder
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

# 2. 训练（保存 models/encoder.pt 与 models/decoder.pt）
python train.py

# 3. 评估（输出 BLEU）
python evaluate.py

# 4. 交互式翻译
python predict.py
```

## 配置（config.py）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| EMBEDDING_DIM | 128 | 词嵌入维度 |
| ENCODER_HIDDEN_DIM | 512 | 编码器 GRU 隐藏层维度（双向） |
| DECODER_HIDDEN_DIM | 1024 | 解码器 GRU 隐藏层维度（= 2×编码器） |
| ENCODER_LAYERS | 1 | 编码器层数 |
| BATCH_SIZE | 128 | 批大小 |
| SEQ_LEN | 30 | 最大序列长度 |
| LEARNING_RATE | 1e-3 | 学习率 |
| EPOCHS | 30 | 训练轮数 |

## 备注

- 平行语料 `data/raw/cmn.txt`（约 4MB，中英双语）已随仓库提供；
  处理后数据由 `process.py` 生成（`data/processed/` 已被 gitignore 排除）。
- BLEU 评估依赖 `nltk`（见根目录 requirements.txt）。
- 脚本使用 `import config`，请务必在 `src` 目录下运行。