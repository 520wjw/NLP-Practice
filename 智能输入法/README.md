# 智能输入法（GRU 下一词预测）

基于 **GRU 循环神经网络** 的中文输入法联想模型：给定上文，预测下一个词并给出 **Top-5 候选**。

## 功能

- 在中文对话语料上训练的下一个词预测（语言模型）
- Top-1 / Top-5 准确率评估
- 交互式联想演示（边输入边给候选词）

## 模型结构

```
Embedding(64) → GRU(hidden=128) → Linear(vocab_size)
```

输入为前 `SEQ_LEN=5` 个词的分词索引，输出词表大小的 logits，取 top-5 作为候选词。

## 目录结构

```
src/
├── process.py     # 语料预处理：jieba 分词 → 构建词表 / 训练样本
├── tokenizer.py   # jieba 分词器封装（含词表加载）
├── dataset.py     # Dataset / DataLoader
├── model.py       # InputMethodModel（GRU）
├── train.py       # 训练
├── evaluate.py    # 评估（Top-1 / Top-5 准确率）
├── predict.py     # 交互式预测
└── config.py      # 超参数配置
```

## 使用

```bash
cd src

# 1. 数据预处理（生成 data/processed/vocab.txt 与 indexed_train/test.jsonl）
python process.py

# 2. 训练（保存 models/model.pt）
python train.py

# 3. 评估
python evaluate.py

# 4. 交互式预测
python predict.py
```

## 配置（config.py）

| 参数 | 值 | 说明 |
| --- | --- | --- |
| SEQ_LEN | 5 | 输入序列长度 |
| BATCH_SIZE | 64 | 批大小 |
| EMBEDDING_DIM | 64 | 词嵌入维度 |
| HIDDEN_SIZE | 128 | GRU 隐藏层维度 |
| LEARNING_RATE | 1e-3 | 学习率 |
| EPOCHS | 30 | 训练轮数 |

## 备注

- 原始对话语料 `data/raw/hundredcv_chat.jsonl`（约 64MB）因体积较大未纳入仓库
  （已被根目录 `.gitignore` 排除），请自行准备后运行 `process.py`。
- 脚本使用 `import config`，请务必在 `src` 目录下运行。