import torch
from tqdm import tqdm

import config
from dataset import get_dataloader
from model import ReviewAnalyzeModel
from predict import predict_batch

def evaluate_model(dataloader, model, device):
      correct = 0
      total = 0

      for batch in tqdm(dataloader, desc="评估"):
            input_ids = batch['input_ids'].to(device)   # input_ids.shape: (batch_size, seq_len)
            attention_mask = batch['attention_mask'].to(device)   # attention_mask.shape: (batch_size, seq_len)
            labels = batch['label'].to(device)   # labels.shape: (batch_size,)

            # 预测每个样本的正面情感概率
            probs = predict_batch(input_ids, attention_mask, model)   # probs 是 float 列表

            # 将概率转换为预测标签（>= 0.5 为正面）
            preds = [1 if p >= 0.5 else 0 for p in probs]

            # 计算准确数量
            for pred, label in zip(preds, labels):
                  if pred == int(label.item()):
                        correct += 1
                  total += 1

      # 输出准确率
      acc = correct / total if total > 0 else 0
      print("======= 评估结果 =======")
      print(f"准确率: {acc:.4f}")
      print("========================")

def run_evaluate():
      # 设置运行设备
      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

      # 加载模型
      model = ReviewAnalyzeModel().to(device)
      model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt', map_location=device))

      # 加载测试数据集
      dataloader = get_dataloader(train=False)

      # 执行评估
      evaluate_model(dataloader, model, device)

if __name__ == '__main__':
      run_evaluate()