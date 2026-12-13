from torch.utils.data import Dataset


class LanguageModelDataset(Dataset):
    def __init__(self, ids, block_size):

        self.ids = ids
        self.block_size = block_size

    def __len__(self):
        return (len(self.ids) - 1) // self.block_size

    def __getitem__(self, ids):
        start = ids * self.block_size
        input_ids = self.ids[start : start + self.block_size]
        targets = self.ids[start + 1 : start + 1 + self.block_size]
        return input_ids, targets
