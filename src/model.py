from torch import nn

from src import config


class InputMethodModel(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size,
                                      embedding_dim=config.embedding_dim)#随机初始化
        self.rnn = nn.RNN(input_size=config.embedding_dim,
                          hidden_size=config.hidden_size,batch_first=True)
        self.linear = nn.Linear(in_features=config.hidden_size,
                                out_features=vocab_size)


    def forward(self,x):
        #x.shape:batch_size,seq_len
        embed = self.embedding(x)
        #embed.shape = batch_size,seq_len,embeding_dim
        output,hn = self.rnn(embed)
        #output.shape = batch_size,seq_len,hidden_size
        #output只取最后一个时间步的隐藏状态
        last_hidden_state = output[:,-1,:]
        #last_hidden_state.shape = batch_size,hidden_size
        output = self.linear(last_hidden_state)
        #output.shape:batch_size,vocab_size
        return output
