from contextlib import nullcontext

import torch
from tqdm import tqdm

import config
from dataset import get_dataloader
from model import ReviewAnalyzeModel

def train_one_epoch(model, dataloader, optimizer, loss_fn, device, scaler):

    model.train()

    total_loss = torch.zeros((), device=device)

    for batch in tqdm(dataloader, desc="训练"):

        input_ids = batch["input_ids"].to(
            device,
            non_blocking=True
        )

        attention_mask = batch["attention_mask"].to(
            device,
            non_blocking=True
        )

        labels = batch["label"].float().to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = loss_fn(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.detach()

    return (total_loss / len(dataloader)).item()

# 模型训练主函数
def train():
      # 选择运行设备
      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      print(f"device: {device}")

      # 输入形状固定（padding 到 SEQ_LEN），开启 cudnn benchmark 可显著加速卷积/循环内核选择
      if device.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # 混合精度缩放器
            scaler = torch.amp.GradScaler('cuda')
      else:
            scaler = None

      # 加载训练数据集
      dataloader = get_dataloader(train=True)
      print("数据集加载完成")

      # 初始化模型并移动到设备（是否冻结 BERT 由 config.FREEZE_BERT 控制）
      model = ReviewAnalyzeModel(freeze_bert=config.FREEZE_BERT).to(device)

      # 使用 AdamW 优化器
      try:
            optimizer = torch.optim.AdamW(
                  model.parameters(),
                  lr=config.LEARNING_RATE,
                  weight_decay=0.01,
                  fused=True
            )
      except Exception:
            optimizer = torch.optim.AdamW(
                  model.parameters(),
                  lr=config.LEARNING_RATE,
                  weight_decay=0.01
            )

      # 使用带 sigmoid 的二分类交叉熵损失函数
      loss_function = torch.nn.BCEWithLogitsLoss()

      # 多轮训练
      best_loss = float("inf")
      for epoch in range(1, config.EPOCHS + 1):
            print(f"========== Epoch {epoch} ==========")
            avg_loss = train_one_epoch(model, dataloader, optimizer, loss_function, device, scaler)

            print(f"训练集loss: {avg_loss:.4f}")

            # 保存训练好的模型
            if avg_loss < best_loss:
                  best_loss = avg_loss
                  torch.save(model.state_dict(), config.MODELS_DIR / 'model.pt')

if __name__ == '__main__':
      train()