# NLP-Practice · NLP 练习项目合集

> 基于 PyTorch 的 NLP 学习项目集合，从 RNN 基线到 Transformer、BERT 预训练模型微调，
> 覆盖 **文本分类（情感分析）**、**机器翻译**、**输入法联想（语言模型）** 三大方向。

## 📦 项目列表

| 项目 | 方向 | 模型 | 简介 |
| --- | --- | --- | --- |
| [智能输入法](智能输入法/) | 输入法联想 / 语言模型 | GRU | 基于大规模中文对话语料的下一词预测，输出 Top-5 候选 |
| [review_analyze_bert](review_analyze_bert/) | 情感分析（二分类） | BERT（bert-base-chinese 微调） | 电商评论正面/负面情感分类 |
| [review_analyze_gru](review_analyze_gru/) | 情感分析（二分类） | GRU + jieba 分词 | 情感分析任务的 RNN 基线实现 |
| [review_analyze_lstm](review_analyze_lstm/) | 情感分析（二分类） | LSTM + jieba 分词 | 情感分析任务的 LSTM 基线实现 |
| [translation-attention](translation-attention/) | 中英机器翻译 | Seq2Seq（双向 GRU）+ Attention | 引入注意力机制的翻译模型 |
| [translation-seq2seq](translation-seq2seq/) | 中英机器翻译 | Seq2Seq（双向 GRU，无注意力） | 基础编码器-解码器翻译基线 |
| [translation-transformer](translation-transformer/) | 中英机器翻译 | Transformer（自实现） | 从零实现的 Transformer 翻译模型 |

## 🗂 目录结构

```
NLP-Practice/
├── 智能输入法/                  # 输入法联想（GRU 语言模型）
├── review_analyze_bert/        # BERT 情感分析
├── review_analyze_gru/         # GRU 情感分析
├── review_analyze_lstm/        # LSTM 情感分析
├── translation-attention/      # Seq2Seq + Attention 中英翻译
├── translation-seq2seq/        # 基础 Seq2Seq 中英翻译
├── translation-transformer/    # Transformer 中英翻译
├── README.md
├── requirements.txt
└── LICENSE
```

每个子项目内部结构统一：

```
项目/
├── data/
│   ├── raw/          # 原始数据（部分大文件未纳入仓库，见下方注意事项）
│   └── processed/    # 处理后数据（由 process.py 生成，gitignore 排除）
├── models/           # 训练产物（gitignore 排除）
├── pretrained/       # 预训练模型（gitignore 排除，仅 BERT 项目需要）
└── src/
    ├── process.py    # 数据预处理
    ├── dataset.py    # Dataset / DataLoader
    ├── model.py      # 模型定义
    ├── train.py      # 训练
    ├── evaluate.py   # 评估
    ├── predict.py    # 交互式预测
    └── config.py     # 超参数配置
```

## ⚙️ 环境要求

- Python 3.10+（本项目在 Python 3.13 下开发调试）
- PyTorch 2.x（推荐安装带 CUDA 的版本以加速训练；无 GPU 也可 CPU 运行）
- 其余依赖统一安装：

```bash
pip install -r requirements.txt
```

## 🚀 快速开始

每个子项目流程一致：**process（数据预处理）→ train（训练）→ evaluate（评估）→ predict（预测）**，
均在子项目 `src` 目录下运行，例如：

```bash
cd translation-attention/src
python process.py
python train.py
python evaluate.py
python predict.py
```

各子项目的具体命令与参数见其自带 README。

## ⚠️ 注意事项

- 大文件与可重新生成的数据已被 `.gitignore` 排除，未纳入仓库：
  - `pretrained/`：BERT 预训练权重约 1.6GB，单文件超过 GitHub 100MB 限制，需自行从
    [Hugging Face](https://huggingface.co/bert-base-chinese) 下载后放置；
  - `models/`：训练产物权重，运行 `train.py` 即可重新生成；
  - `data/processed/`：处理后数据，运行各项目 `process.py` 即可重新生成；
  - `智能输入法/data/raw/hundredcv_chat.jsonl`（约 64MB 原始对话语料）需自行准备。
- 训练/评估/预测脚本使用 `import config`，请以 `src` 为工作目录运行。

## 📄 License

[MIT](LICENSE)