import pandas as pd
import torch
import config
from torch.utils.data import Dataset,DataLoader


class InputMethodDataset(Dataset):

    def __init__(self,path):
        self.data = pd.read_json(path,lines=True,orient='records').to_dict(orient='records')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        input_tensor = torch.tensor(self.data[index]['input'],dtype=torch.long)#返回张量
        target_tensor = torch.tensor(self.data[index]['target'],dtype=torch.long)
        return input_tensor,target_tensor


def get_Dataloader(train=True):
    path = config.processed_data_dir/('train.jsonl' if train else 'test.jsonl')
    dataset = InputMethodDataset(path)
    return DataLoader(dataset,batch_size=config.batch_size,shuffle=True)



if __name__ == '__main__':
    train_dataloader = get_Dataloader()
    test_dataloader = get_Dataloader(train=False)
    print(len(train_dataloader))
    print(len(test_dataloader))

    for input_tensor,target_tensor in train_dataloader:
        print(input_tensor.shape)#batch_size,seq_len
        print(target_tensor.shape)#batch_size 1维
        break