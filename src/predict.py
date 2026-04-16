import jieba
import torch
import config
from model import InputMethodModel
from src.tokenizer import JiebaTokenizer


def predict_batch(model,inputs):
    '''

    :param model: 模型
    :param inputs: 输入，shape:[batch_size,seq_len]
    :return: 预测结果 shape:[batch_size,5]
    '''
    model.eval()
    with torch.no_grad():#禁用梯度计算，不推导只得到结果，只需要模型的预测结果，不需要训练它，所以别做梯度相关的无用功，省点内存 / 速度！”
        output = model(inputs)
    top5_indexs = torch.topk(output, k=5).indices
    # top5.shape:[batch_size,5],batch_size=1
    top5_indexs_list = top5_indexs.tolist()
    return top5_indexs_list

def predict(text,tokenizer,device,model):

    # 处理输入
    indexs = tokenizer.encode(text)
    input_tensor = torch.tensor([indexs],dtype=torch.long)
    input_tensor = input_tensor.to(device)
    #预测逻辑
    top5_indexs_list = predict_batch(model,input_tensor)
    top5_tokens = [tokenizer.index2word[index] for index in top5_indexs_list[0]]
    return top5_tokens

def run_predict():
    # 确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载词表
    tokenizer = JiebaTokenizer.from_vocab(config.model_dir/'vocab.txt')
    # with open(config.model_dir / 'vocab.txt', 'r', encoding='utf-8') as f:
    #     vocab_list = [line.strip() for line in f.readlines()]  # 去除/n
    # word2index = {word: index for index, word in enumerate(vocab_list)}
    # index2word = {index: word for index, word in enumerate(vocab_list)}
    print('词表加载成功')
    # 模型
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.model_dir / 'best.pth'))
    print('模型加载成功')

    print('欢迎使用输入法预测模型（输入q或quit退出）')
    input_history = ''
    while True:
        user_input = input('> ')
        if user_input in['q','quit']:
            print('欢迎下次再来')
            break
        if user_input.strip() == '':
            print('请输入内容')
            continue
        input_history += user_input
        print(f'输入历史:{input_history}')
        top5_tokens = predict(input_history,tokenizer,device,model)
        print(f'预测结果:{top5_tokens}')
if __name__=='__main__':
    run_predict()