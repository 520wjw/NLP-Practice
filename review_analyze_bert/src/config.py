# config.py

from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).parent.parent

# 路径设置
MODELS_DIR = BASE_DIR / 'models'   # 模型参数保存路径
PROCESSED_DATA_DIR = BASE_DIR / 'data' / 'processed'   # 已处理数据存放路径（如 token 序列）
RAW_DATA_DIR = BASE_DIR / 'data' / 'raw'   # 原始 CSV 或文本数据路径
LOGS_DIR = BASE_DIR / 'logs'   # TensorBoard 日志保存路径
PRE_TRAINED_DIR = BASE_DIR / 'pretrained'   # 本地预训练模型存放路径

# 训练超参数
SEQ_LEN = 128   # 最大序列长度
BATCH_SIZE = 96   # 批处理大小
LEARNING_RATE = 1e-5   # 学习率
# BERT 微调 3~5 轮即可收敛，原 30 轮不仅慢还容易过拟合
EPOCHS = 30   # 训练轮数

# 是否冻结 BERT 主干、只训练分类头。
# False = 全量微调（精度更高，但慢）；True = 冻结（快 2~3 倍，精度略降）
FREEZE_BERT = False

# DataLoader 数据加载线程数（Windows 上建议 2~8）
NUM_WORKERS = 4