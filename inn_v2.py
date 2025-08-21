import torch
from copy import copy
device = "cuda" if torch.cuda.is_available() else "cpu"

# Optional: shortcut so you don’t have to write device=…
torch.set_default_tensor_type(
    "torch.cuda.FloatTensor" if device == "cuda" else "torch.FloatTensor"
)

class inn(torch.nn.Module):
    def __init__(self,input_dim=81,latent_dim=1000,inner_dim = [100],output_dim=81*10):
        super().__init__()
        self.latent_dim =latent_dim
        self.inner_dim = inner_dim[0]
        self.input_dim=input_dim
        self.Q_layer = torch.nn.Linear(input_dim, latent_dim)
        self.R_layer_1 = torch.nn.Linear(latent_dim, self.inner_dim )
        self.R_layer_2 = torch.nn.Linear(self.inner_dim,latent_dim)
        self.S_layer = torch.nn.Linear(latent_dim, output_dim)
        self.tanh = torch.nn.Tanh()
        self.softmax = torch.nn.Softmax(dim=10)
        self.sigmoid = torch.nn.Sigmoid()
        self.leaky_relu = torch.nn.LeakyReLU()
        self.default_activation = torch.nn.Sigmoid()
    def compute_u_fixed(self,d,u=None):
        if u == None:
            u = torch.ones(d.shape[0],self.latent_dim) 
        d = self.first_layer_pass(d)
        max_val = 3
        iter = 0
        max_tol = 1e-3
        max_iter = 4500
        while max_val > max_tol and iter < max_iter:
            old = copy(u)
            u = self.latent_pass(d,u)
            max_val = torch.abs(u - old).max()
            iter += 1
        if iter >= max_iter:
            print('max iter: tol = ',max_val)
        return u
    

    def latent_pass(self,d,u):
        filt = (torch.cat([(d ==0).int()[:,:self.input_dim],torch.ones(d.shape[0],self.latent_dim-self.input_dim)],dim=1) != 0).int()
        u = self.default_activation(self.R_layer_2(self.default_activation(self.R_layer_1(u))))
        p = d + u * filt
        return p
    
    def forward(self,d,u=None):
        u = self.compute_u_fixed(d,u=None)
        ret = self.final_layer_pass(u)
        return ret

    def first_layer_pass(self,d):
        return torch.cat([d,torch.zeros(d.shape[0],self.latent_dim-self.input_dim)],dim=1)
        # return self.default_activation(self.Q_layer(d))

    def final_layer_pass(self,u):
        # return u
        return (self.S_layer(u))
    

    def single_pass(self,d,u):
        D = self.first_layer_pass(d)
        u = self.latent_pass(D,u)
        ret = self.final_layer_pass(u)
        return ret