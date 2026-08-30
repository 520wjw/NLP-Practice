from datasets import load_dataset, ClassLabel
from transformers import AutoTokenizer
import config

def process_data():
      # 加载原始 CSV 数据
      dataset = load_dataset('csv', data_files=str(config.RAW_DATA_DIR / 'online_shopping_10_cats.csv'))['train']

      # 过滤空评论和非二分类标签
      dataset = dataset.filter(lambda x: x['review'] is not None and x['review'].strip() != '' and x['label'] in [0, 1])

      # 划分训练集和测试集
      dataset = dataset.cast_column("label", ClassLabel(names=["neg", "pos"]))
      dataset_dict = dataset.train_test_split(test_size=0.2, seed=42, stratify_by_column='label')
      print("数据划分完成")

      # 加载分词器
      tokenizer = AutoTokenizer.from_pretrained(config.PRE_TRAINED_DIR / 'bert-base-chinese')

      # 编码函数
      def tokenize(example):
            encoded = tokenizer(
                  example['review'],
                  max_length=config.SEQ_LEN,
                  truncation=True,
                  padding='max_length'
            )
            return {
                  'input_ids': encoded['input_ids'],
                  'attention_mask': encoded['attention_mask']
            }

      # 对训练和测试集分别编码
      dataset_dict = dataset_dict.map(tokenize, batched=True)
      print("分词完成")

      # 删除字段
      dataset_dict = dataset_dict.remove_columns(['review', 'cat'])

      # 保存处理结果
      dataset_dict['train'].save_to_disk(str(config.PROCESSED_DATA_DIR / 'train'))
      dataset_dict['test'].save_to_disk(str(config.PROCESSED_DATA_DIR / 'test'))
      print("保存完成")

if __name__ == '__main__':
      process_data()