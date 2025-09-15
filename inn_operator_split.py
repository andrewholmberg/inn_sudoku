import torch
from copy import copy
from scipy.linalg import null_space

def create_constraint_matrix():
    A = torch.zeros(729,81*4)
    for i in range(81):
        A[:,i] = torch.cat([torch.zeros(i*9),torch.ones(9),torch.zeros((80 - i)*9)])
    for i in range(9):
        A[i*81:(i+1)*81,81+(i*9):81+(i+1)*9] = torch.tile(torch.eye(9),(9,1))
    A[:,81*2:81*3] = torch.tile(torch.eye(81),(9,1))
    A[:,81*3:81*4] = torch.kron(torch.eye(3),torch.kron(torch.ones(3,1),torch.kron(torch.eye(3),torch.kron(torch.ones(3,1),torch.eye(9)))))
    return A.T
class basic_inn(torch.nn.Module):
    def __init__(self):
        super(basic_inn, self).__init__()
        self.latent_dim = 729
        self.input_layer_1 = torch.nn.Linear(810,self.latent_dim)
        self.inner_layer = torch.nn.Linear(self.latent_dim,self.latent_dim)
        self.output_layer_1 = torch.nn.Linear(self.latent_dim,self.latent_dim)
        
        self.activation = torch.nn.Sigmoid()
        self.sigmoilatentd = torch.nn.Sigmoid()
        self.A=create_constraint_matrix()
        self.A_pinv = torch.linalg.pinv(self.A)
        # self.A_null_space = torch.tensor(null_space(self.A))
        self.b = torch.ones(self.A.shape[0])
        self.lsq_sol = torch.linalg.lstsq(self.A,self.b)[0]
        U,S,V = torch.linalg.svd(self.A)
        rank = (S > 1e-10).sum().item()
        self.N = V[rank:].T
        self.P = self.N@self.N.T


        '''ADD ASSERTION FOR Q_LIST SHAPE'''
        # for i in range(1,len(latent_structure)-1):
        #     self.Q_list.append(torch.nn.Linear(latent_structure[i],latent_structure[i+1]))
        # for i in range(len(recurrent_structure)-1):
        #     self.R_list.append(torch.nn.Linear(recurrent_structure[i],recurrent_structure[i+1]))
        
        # for i in range(len(output_structure)-1):
        #     self.S_list.append(torch.nn.Linear(output_structure[i],output_structure[i+1]))

    def projection_1(self,u):
        shp = u.shape
        # print(shp,self.N.shape,self.P.shape,self.lsq_sol.shape)
        #might need to use torch.expand here...
        # x = self.lsq_sol + (u - self.lsq_sol)@self.P
        # assert x.shape == shp
        # print(self.A.shape,u.shape,self.b.shape)
        # print('projection 1 shapes', (self.A@u.T).shape , self.b.shape)
        # print((self.A_pinv@(self.A@u.T - self.b.reshape(-1,1))).shape)
        # print(u.shape,  self.A_pinv@(self.A.T@u - self.b).shape)
        return (u.T - self.A_pinv@(self.A@u.T - self.b.reshape(-1,1))).T
    
    def projection_2(self,u):
        return torch.clamp(u,min=0,max=1)
    
    def forward(self,X,u = None):
        u = self.compute_fixed_point(X)
        u = self.output_layer_pass(u)
        return u
    
    def compute_fixed_point(self,X):
        D = self.initial_layer_pass(X)
        tol = 1e0
        min_tol = 1e-6
        u = torch.zeros(D.shape)
        iter = 1
        while (tol > min_tol) and iter < 1000:
            u_old = copy(u)
            u = self.latent_layer_pass(D, u)
            diff = torch.abs(u - u_old)
            tol = torch.max(diff)
            iter += 1
        if iter >= 3000:
            print('max iter', tol)
        return u
    
    def latent_layer_pass(self,D,u):
        u = D+u
        x = self.projection_1(u)
        y = self.projection_2(2*x - u - .5*self.activation(self.inner_layer(x)))
        # u = self.activation(self.inner_layer(u))
        return u + (y - x)

    def single_pass(self,X,u):
        D = self.initial_layer_pass(X)
        u = self.latent_layer_pass(D,u)
        u = self.output_layer_pass(u)
        return u
    
    def initial_layer_pass(self,X):
        X = torch.flatten(X,1)
        X = self.activation(self.input_layer_1(X))
        return X
    
    def output_layer_pass(self,u):
        return self.projection_1(self.activation(self.output_layer_1(u)))