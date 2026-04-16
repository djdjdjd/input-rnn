import time
from tokenizer import JiebaTokenizer
import torch
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import config
from dataset import get_Dataloader
from model import InputMethodModel


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    '''

    :param model: 模型
    :param dataloader: 数据集
    :param loss_fn: 损失函数
    :param optimizer: 优化器
    :param device: 设备
    :return: 当前epoch平均loss
    '''
    model.train()
    total_loss = 0
    for inputs,targets in tqdm(dataloader,desc='训练'):
        inputs = inputs.to(device)
        targets = targets.to(device)
        #inputs.shape:batch_size,seq_len
        #targets.shape:batch_size

        # 前向转播
        outputs = model(inputs)
        # outputs.shape:batch_size,vocab_size
        loss = loss_fn(outputs, targets)

        # 反向传播
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss +=loss.item()
    return total_loss/len(dataloader) # len(dataloader) = 总样本数/批次




def train():
    #确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #数据集
    dataloader = get_Dataloader()

    #加载词表
    tokenizer = JiebaTokenizer.from_vocab(config.model_dir/'vocab.txt')
    # with open(config.model_dir/'vocab.txt','r',encoding='utf-8')as f:
    #     vocab_list = [line.strip() for line in f.readlines()]#去除/n

    #模型
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)

    #损失函数
    loss_fn = torch.nn.CrossEntropyLoss()

    #优化器
    optimizer = torch.optim.Adam(model.parameters(),lr=config.learning_rate)

    #tensorboard wirter
    writer = SummaryWriter(log_dir=config.logs_dir/time.strftime('%Y-%m-%d_%H-%M-%S'))

    best_loss = float('inf')#初始令best_loss最大
    #开始训练 固定训练脚本
    for epoch in range(1,1+config.epochs):
        print('='*10,f'Epoch:{epoch}','='*10)
        #训练一轮逻辑
        loss = train_one_epoch(model,dataloader,loss_fn,optimizer,device)
        print(f'loss:{loss}')

        #记录训练结果
        writer.add_scalar('loss',loss,epoch)

        #保存模型
        if loss < best_loss:
            best_loss = loss
            #保存的模型参数，字典形式
            torch.save(model.state_dict(),config.model_dir/'best.pth')
            print('模型保存成功')
    writer.close()



if __name__ =='__main__':
    train()