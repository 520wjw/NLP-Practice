from pathlib import Path

# 项目根目录
ROOT_DIR = Path(__file__).parent.parent

# 数据路径
RAW_DATA_DIR = ROOT_DIR / 'data' / 'raw'
PROCESSED_DATA_DIR = ROOT_DIR / 'data' / 'processed'

# 模型路径（torch.save 支持中文路径）
MODELS_DIR = ROOT_DIR / 'models'

# 训练参数
SEQ_LEN = 5          # 输入序列长度
BATCH_SIZE = 64      # 批大小
EMBEDDING_DIM = 64   # 嵌入层维度
HIDDEN_DIM = 128     # LSTM 隐藏层维度
LEARNING_RATE = 1e-3  # 学习率
EPOCHS = 30          # 训练轮数