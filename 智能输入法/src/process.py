"""
数据预处理脚本：从本地 raw 目录加载 HundredCV-Chat 数据集，
提取对话文本，jieba 分词，构建词表，生成 input/target 索引对。
"""
import json
import random

from tqdm import tqdm

import config
from tokenizer import JiebaTokenizer


def extract_dialog_text(dialog):
    """
    从 dialog 列表中提取纯文本内容。

    :param dialog: 对话列表，每项形如 "user1:内容" 或 "user2:内容"。
    :return: 纯文本列表。
    """
    texts = []
    for line in dialog:
        # 去掉 "user1:" / "user2:" 前缀
        if ':' in line:
            text = line.split(':', 1)[1].strip()
        else:
            text = line.strip()
        if text:
            texts.append(text)
    return texts


def build_samples(tokenizer, texts, seq_len):
    """
    用滑动窗口生成训练样本。

    :param tokenizer: 分词器。
    :param texts: 文本列表。
    :param seq_len: 输入序列长度。
    :return: (inputs, targets) 索引对列表。
    """
    samples = []
    for text in texts:
        # 分词并编码
        tokens = tokenizer.encode(text)
        if len(tokens) < 2:
            continue
        # 滑动窗口：输入 seq_len 个词，预测下一个词
        for i in range(len(tokens) - 1):
            start = max(0, i - seq_len + 1)
            input_ids = tokens[start:i + 1]
            # 若不足 seq_len，用 unk 索引填充
            if len(input_ids) < seq_len:
                input_ids = [tokenizer.unk_token_index] * (seq_len - len(input_ids)) + input_ids
            target_id = tokens[i + 1]
            samples.append((input_ids, target_id))
    return samples


def main():
    """
    主流程：加载数据 → 分词 → 构建词表 → 生成样本 → 保存。
    """
    print('========== 数据预处理 ==========')

    # 1. 从本地 raw 目录加载 HundredCV-Chat 数据集
    raw_file = config.RAW_DATA_DIR / 'hundredcv_chat.jsonl'
    print(f'加载本地数据集: {raw_file}')
    with open(raw_file, 'r', encoding='utf-8') as f:
        samples = [json.loads(line) for line in f]
    print(f'共加载 {len(samples)} 个对话样本')

    # 2. 提取所有对话文本
    print('提取对话文本...')
    all_texts = []
    for sample in tqdm(samples, desc='提取对话'):
        all_texts.extend(extract_dialog_text(sample['dialog']))
    print(f'共提取 {len(all_texts)} 条对话文本')

    # 3. 划分训练/测试集（90% / 10%）
    random.seed(42)
    random.shuffle(all_texts)
    split_idx = int(len(all_texts) * 0.9)
    train_texts = all_texts[:split_idx]
    test_texts = all_texts[split_idx:]
    print(f'训练集: {len(train_texts)} 条, 测试集: {len(test_texts)} 条')

    # 4. 构建词表
    print('构建词表...')
    JiebaTokenizer.build_vocab(train_texts, config.PROCESSED_DATA_DIR / 'vocab.txt')
    tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'vocab.txt')
    print(f'词表大小: {tokenizer.vocab_size}')

    # 5. 生成训练/测试样本
    print('生成训练样本...')
    train_samples = build_samples(tokenizer, train_texts, config.SEQ_LEN)
    print(f'训练样本数: {len(train_samples)}')

    print('生成测试样本...')
    test_samples = build_samples(tokenizer, test_texts, config.SEQ_LEN)
    print(f'测试样本数: {len(test_samples)}')

    # 6. 保存为 JSONL 文件
    print('保存数据...')
    with open(config.PROCESSED_DATA_DIR / 'indexed_train.jsonl', 'w', encoding='utf-8') as f:
        for input_ids, target_id in train_samples:
            f.write(json.dumps({'input': input_ids, 'target': target_id}) + '\n')

    with open(config.PROCESSED_DATA_DIR / 'indexed_test.jsonl', 'w', encoding='utf-8') as f:
        for input_ids, target_id in test_samples:
            f.write(json.dumps({'input': input_ids, 'target': target_id}) + '\n')

    print('========== 数据预处理完成 ==========')


if __name__ == '__main__':
    main()