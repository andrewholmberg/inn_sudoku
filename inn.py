import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Optional: shortcut so you don’t have to write device=…
torch.set_default_tensor_type(
    "torch.cuda.FloatTensor" if device == "cuda" else "torch.FloatTensor"
)

class inn(torch.nn.Module):
    def __init__(self,input_dim,latent_dim,output_dim):
        super().__init__()
        self.latent_dim =latent_dim
        self.Q_layer = torch.nn.Linear(input_dim, latent_dim//2)
        self.R_layer = torch.nn.Linear(latent_dim, latent_dim - latent_dim//2)
        self.S_layer = torch.nn.Linear(latent_dim - latent_dim//2, output_dim)
        self.tanh = torch.nn.Tanh()
        self.softmax = torch.nn.Softmax()
        self.sigmoid = torch.nn.Sigmoid()
        self.relu = torch.nn.ReLU()
    def compute_u_fixed(self,d,u=None):
        # print(self.R_layer.shape)
        # assert u.shape == self.R_layer.shape
        
        d_latent = self.relu(self.Q_layer(d))
        if u == None:
            u = torch.ones(d_latent.shape[0],self.latent_dim - self.latent_dim//2)
        old = torch.cat([d_latent,u],dim=1)
        iter = 0
        while (iter == 0 or torch.mean(torch.norm(u - old, dim=1)) > 1e-5) and iter < 100:
            old = u
            plug = torch.cat([d_latent,u],dim=1)
            u = self.relu(self.R_layer(plug))
            iter += 1
        return u
    def latent_pass(self,d,u):
        d_latent = self.relu(self.Q_layer(d))
        return self.relu(self.R_layer(torch.cat([d_latent,u],dim=1)))
    
    def forward(self,d,u=None):
        # print(self.R_layer.shape)
        # assert u.shape == self.R_layer.shape
        u = self.compute_u_fixed(d,u=None)
        ret = self.softmax(self.S_layer(u))
        return ret
    # def explicit_model():


    def single_pass(self,d,u):
        d_latent = self.relu(self.Q_layer(d))
        plug = torch.cat([d_latent, u],dim=1)
        u = self.relu(self.R_layer(plug))
        ret = self.softmax(self.S_layer(u))
        return ret