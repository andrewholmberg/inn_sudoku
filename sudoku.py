import pandas as pd
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Optional: shortcut so you don’t have to write device=…
torch.set_default_tensor_type(
    "torch.cuda.FloatTensor" if device == "cuda" else "torch.FloatTensor"
)
class sudoku:

    def __init__(self,normal_init = True,num_data_points = 1e5):
        if normal_init:
            self.df = pd.read_csv('sudoku.csv')[:int(num_data_points)]
        else: 
            self.df = pd.read_csv('shortened_sudoku.csv')
        max_len = self.df['puzzle'].str.len().max()
        # self.data_arr = torch.tensor(self.df['puzzle'].values.astype(f'U{max_len}').view(f'U1').reshape(len(self.df), -1).astype(int)).float().reshape(-1).int()


        int_tensor = torch.tensor(
            self.df["puzzle"]
                .values.astype(f"U{max_len}")   # fixed-width unicode
                .view("U1")                     # split into single characters
                .reshape(len(self.df), -1)      # (batch, seq_len)
                .astype(float)                    # characters → ints
        ).long()   
        self.data_arr = int_tensor
        self.hot_data_arr = torch.nn.functional.one_hot(int_tensor, num_classes = 10).reshape(-1,810).float()

        int_tensor = torch.tensor(
            self.df["solution"]
                .values.astype(f"U{max_len}")   # fixed-width unicode
                .view("U1")                     # split into single characters
                .reshape(len(self.df), -1)      # (batch, seq_len)
                .astype(float)                    # characters → ints
        ).long()   
        self.result_arr = int_tensor.float()
        # self.hot_result_arr = torch.nn.functional.one_hot(int_tensor, num_classes = 10).reshape(-1,810).float()
    def save_small_dataset(self,n=20000):
        self.df[:n].to_csv('shortened_sudoku.csv')


    def return_sudoku(self):
        return self.df