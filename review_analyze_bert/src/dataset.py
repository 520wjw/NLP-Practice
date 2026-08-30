from datasets import load_from_disk
from torch.utils.data import DataLoader

import config

def get_dataset(train=True):
      path = config.PROCESSED_DATA_DIR / ('train' if train else 'test')
      dataset = load_from_disk(str(path))

      # 设置为 PyTorch 格式，列自动转换为 tensor
      dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

      return dataset

def get_dataloader(train=True):
      dataset = get_dataset(train)
      return DataLoader(
            dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
            persistent_workers=config.NUM_WORKERS > 0,
            prefetch_factor=2 if config.NUM_WORKERS > 0 else None,
      )
# 数据加载测试入口
if __name__ == '__main__':
      dataloader = get_dataloader(train=True)
      for batch in dataloader:
            print({k: v.shape for k, v in batch.items()})
            break