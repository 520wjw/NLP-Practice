# review_analyze_lstm（LSTM 情感分析）

基于 **LSTM + jieba 分词** 的电商评论情感二分类（正面 / 负面），是 BERT 版本
（[review_analyze_bert](../review_analyze_bert/)）的轻量 RNN 基线实现。

## 模型结构

```
jieba 分词 → Embedding → LSTM → 隐藏状态 → Linear(1) → sigmoid
```

损失函数为 `BCEWithLogitsLoss`。

## 目录结构

```
src/
├── process.py     # 数据预处理：CSV → jieba 分词 → 构建词表
├── tokenizer.py   # jieba 分词器封装
├── dataset.py     # Dataset / DataLoader
├── model.py       # ReviewAnalyzeModel（LSTM）
├── train.py       # 训练
├── evaluate.py    # 测试集评估（准确率）
├── predict.py     # 交互式评论预测
└── config.py      # 超参数配置
```

## 使用

```bash
cd src

# 1. 数据预处理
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
| SEQ_LEN | 5 | 输入序列长度（截断） |
| BATCH_SIZE | 64 | 批大小 |
| EMBEDDING_DIM | 64 | 词嵌入维度 |
| HIDDEN_DIM | 128 | LSTM 隐藏层维度 |
| LEARNING_RATE | 1e-3 | 学习率 |
| EPOCHS | 30 | 训练轮数 |

## 备注

- 数据源 `data/raw/online_shopping_10_cats.csv`（10 类商品评论）已随仓库提供，
  处理后数据由 `process.py` 生成（`data/processed/` 已被 gitignore 排除）。
- 脚本使用 `import config`，请务必在 `src` 目录下运行。