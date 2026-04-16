import jieba
from tqdm import tqdm

from src import config


class JiebaTokenizer:
    unk_token = '<unk>'
    def __init__(self,vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        self.word2index = {word : index for index,word in enumerate(vocab_list)}
        self.index2word = {index : word for index, word in enumerate(vocab_list)}
        self.unk_token_index = self.word2index[self.unk_token]


    @staticmethod
    def tokenize(text):#进行分词
        return jieba.lcut(text)

    def encode(self,text):#词进行分词，token转索引
        tokens = self.tokenize(text)
        return [self.word2index.get(token,self.unk_token_index) for token in tokens]

    @classmethod
    def build_vocab(cls,sentences,vocab_path):
        # 4.构建词表
        # set()创建一个不能重复的空集合
        vocab_set = set()
        for sentence in tqdm(sentences, desc='构建词表'):
            vocab_set.update(jieba.lcut(sentence))
        vocab_list = [cls.unk_token] + list(vocab_set)
        print(f'词表大小:{len(vocab_list)}')

        # 5.保存词表
        with open(vocab_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(vocab_list))

    @classmethod
    def from_vocab(cls,vocab_path):#读文件，得词表，根据词表构建list对象
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]  # 去除/n
        return cls(vocab_list)

if __name__ == '__main__':
    tokenizer = JiebaTokenizer.from_vocab(config.model_dir/'vocab.txt')
    print(f'词表大小:{tokenizer.vocab_size}')
    print(f'特殊符号:{tokenizer.unk_token}')
    print(tokenizer.encode('今天天气不错'))