import jieba
import pandas as pd
import config
from tqdm import tqdm
from tokenizer import JiebaTokenizer
from sklearn.model_selection import train_test_split
##第一步，先处理数据集，将其转化为训练数据集


def build_dataset(sentences,tokenizer):
    indexed_sentence = [[tokenizer.encode(sentence) for sentence in sentences]]

    dataset = []
    for sentence in tqdm(indexed_sentence,desc='构建数据集'):
        for i in range(len(sentence) - config.seq_len):
            input = sentence[i:i + config.seq_len]
            target = sentence[i + config.seq_len]
            dataset.append({'input': input, 'target': target})
    return dataset

def process():
    print('开始处理数据')
    # 1.读取数据集文件,对json文件进行处理
    df = pd.read_json(config.raw_data_dir/'synthesized_.jsonl',
                      lines=True,orient='records').sample(frac=0.1)

    #2.提取句子
    sentences=[]
    for dialog in df['dialog']:
        for sentence in dialog:
            sentences.append(sentence.split('：')[1])
    # print(sentences[0:10])
    print(f'句子总数:{len(sentences)}')

    #3.划分数据集
    train_sentences,test_sentences = train_test_split(sentences,test_size=0.2)

    #4.构建词表
    # #set()创建一个不能重复的空集合
    # vocab_set = set()
    #
    # for sentence in tqdm(train_sentences,desc='构建词表'):
    #     vocab_set.update(jieba.lcut(sentence))
    #
    # vocab_list = ['<unk>'] + list(vocab_set)
    # print(f'词表大小:{len(vocab_list)}')
    JiebaTokenizer.build_vocab(train_sentences, config.model_dir / 'vocab.txt')

    #5.保存词表
    # with open(config.model_dir/'vocab.txt','w',encoding='utf-8') as f:
    #     f.write('\n'.join(vocab_list))

    #6.构建训练集
    tokenizer = JiebaTokenizer.from_vocab(config.model_dir / 'vocab.txt')
    # word2index = {word:index for index,word in enumerate(vocab_list)}
    train_dataset = build_dataset(train_sentences, tokenizer)
    #列表推导式compl 将切好的词对应其词向量输出，0代表unk,
    # indexed_train_sentence = [[word2index.get(token,0)
    # for token in jieba.lcut(sentence)] for sentence in train_sentences]
    #
    # train_dataset = []
    # for sentence in indexed_train_sentence:
    #     for i in range(len(sentence)-config.seq_len):
    #         input = sentence[i:i+config.seq_len]
    #         target = sentence[i+config.seq_len]
    #         train_dataset.append({'input':input,'target':target})
    # print(train_dataset[0:3])
    #eg:先将我们大家很好，分词，lcut,在将词转向量，我：1，们：2 .....以此类推，
    # 再用滑动窗口构建训练集，seq_len = 5,则划分为input=[1,2,3,4,5],target=[6]以此类推构建训练集
    #7.保存训练集
    pd.DataFrame(train_dataset).to_json(config.processed_data_dir/'train.jsonl',
                                        orient='records',lines=True)
    #8.构建测试集
    test_dataset = build_dataset(test_sentences,tokenizer)
    #9.保存测试集
    pd.DataFrame(test_dataset).to_json(config.processed_data_dir / 'test.jsonl',
                                        orient='records', lines=True)
    print('数据处理完毕')
if __name__ == '__main__':
    process()