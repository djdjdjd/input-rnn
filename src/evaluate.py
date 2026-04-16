import torch
import config
from model import InputMethodModel
from dataset import get_Dataloader
from predict import predict_batch
from src.tokenizer import JiebaTokenizer


def evaluate(model, test_dataloader, device):
     top1_acc_count = 0
     top5_acc_count = 0
     total_count = 0
     for inputs,targets in test_dataloader:
        inputs = inputs.to(device)
        #shape: batch_size,seq_len
        targets = targets.tolist()
        #shape: batch_size

        top5_indexs_list = predict_batch(model,inputs)

        for target,top5_indexs in zip(targets,top5_indexs_list):
            total_count +=1
            if target==top5_indexs[0]:
                top1_acc_count+=1
            if target in top5_indexs:
                top5_acc_count+=1
     return top1_acc_count / total_count,top5_acc_count / total_count


def run_evaluate():
    # 确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载词表
    tokenizer = JiebaTokenizer.from_vocab(config.model_dir/'vocab.txt')
    # with open(config.model_dir / 'vocab.txt', 'r', encoding='utf-8') as f:
    #     vocab_list = [line.strip() for line in f.readlines()]  # 去除/n
    # print('词表加载成功')
    # 模型
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.model_dir / 'best.pth'))
    print('模型加载成功')

    #数据集
    test_dataloader = get_Dataloader(train=False)

    #评估逻辑
    top1_acc,top5_acc = evaluate(model,test_dataloader,device)
    print('评估结果')
    print(f'top1_acc:{top1_acc}')
    print(f'top5_acc:{top5_acc}')
if __name__ == '__main__':
    run_evaluate()