# review_analyze_bert（BERT 情感分析）

基于 **bert-base-chinese 预训练模型微调** 的电商评论情感二分类（正面 / 负面）。

## 功能

- 使用预训练中文 BERT 提取 `[CLS]` 向量，接线性分类头输出情感 logits
- 支持混合精度训练（fp16 + GradScaler，利用 Tensor Core 加速）与 `torch.compile` 优化
- 训练时自动保存最优模型；交互式单条评论预测

## 模型结构

```
BERT(bert-base-chinese) → [CLS]（首 token 向量） → Linear(768 → 1) → sigmoid
```

损失函数为 `BCEWithLogitsLoss`。通过 `FREEZE_BERT` 可切换全量微调 / 冻结主干只训练分类头。

## 目录结构

```
src/
├── process.py     # 数据预处理：CSV → 分词编码（padding/truncation 至 SEQ_LEN）→ HF Dataset
├── dataset.py     # 加载处理后数据，构建 DataLoader（多进程 + 锁页内存）
├── model.py       # ReviewAnalyzeModel（BERT + 分类头）
├── train.py       # 训练（混合精度）
├── evaluate.py    # 测试集评估（准确率）
├── predict.py     # 交互式评论预测
└── config.py      # 超参数配置
```

## 使用

```bash
cd src

# 1. 数据预处理（基于 data/raw/online_shopping_10_cats.csv 生成 data/processed/）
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
| SEQ_LEN | 128 | 最大序列长度 |
| BATCH_SIZE | 128 | 批大小 |
| LEARNING_RATE | 1e-5 | 学习率 |
| EPOCHS | 5 | 训练轮数（BERT 微调 3~5 轮即可收敛） |
| FREEZE_BERT | False | 是否冻结 BERT 主干只训练分类头 |
| NUM_WORKERS | 4 | DataLoader 数据加载线程数 |

## 备注

- **预训练权重需自行下载**：`pretrained/bert-base-chinese/`（约 1.6GB）已被 `.gitignore` 排除，
  因单文件超过 GitHub 100MB 限制无法上传。请从
  [Hugging Face - bert-base-chinese](https://huggingface.co/bert-base-chinese) 下载
  `config.json`、`vocab.txt`、`tokenizer.json`、`model.safetensors` 等文件放置到该目录,
  或在 `process.py` / `model.py` 中改用 `AutoTokenizer.from_pretrained('bert-base-chinese')`
  在线加载。
- 训练集约 5 万条、测试集约 1.2 万条（`online_shopping_10_cats.csv`，已随仓库提供）。
- 脚本使用 `import config`，请务必在 `src` 目录下运行。