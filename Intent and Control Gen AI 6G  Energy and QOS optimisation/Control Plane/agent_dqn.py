import torch
import torch.optim as optim
import random
import numpy as np
from collections import deque

class GNNAgent:
    def __init__(self, node_features, edge_index, action_dim, lr=1e-4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.edge_index = torch.tensor(edge_index, dtype=torch.long).to(self.device)
        
        self.encoder = TopologyEncoder(node_features, 64, 32).to(self.device)
        self.q_net = DuelingQNetwork(32, action_dim).to(self.device)
        self.target_net = DuelingQNetwork(32, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        
        self.optimizer = optim.Adam(list(self.encoder.parameters()) + list(self.q_net.parameters()), lr=lr)
        self.memory = deque(maxlen=50000)
        self.gamma = 0.99

    def select_action(self, node_x, epsilon):
        if random.random() < epsilon:
            return random.randint(0, self.q_net.advantage_stream[-1].out_features - 1)
        
        with torch.no_grad():
            node_x = torch.tensor(node_x, dtype=torch.float).to(self.device)
            embedding = self.encoder(node_x, self.edge_index)
            q_values = self.q_net(embedding)
            return q_values.argmax(dim=-1).cpu().numpy()

    def train_step(self, batch_size, weights):
        if len(self.memory) < batch_size: return
        
        batch = random.sample(self.memory, batch_size)
        s, a, r, s_next, d = zip(*batch)
        
        w_e, w_q, l_th, pl_th = weights # Derived from LLM Plane
        
        # Optimized Tensor processing
        s_t = torch.tensor(np.array(s), dtype=torch.float).to(self.device)
        a_t = torch.tensor(a, dtype=torch.long).to(self.device)
        r_t = torch.tensor(r, dtype=torch.float).to(self.device)
        sn_t = torch.tensor(np.array(s_next), dtype=torch.float).to(self.device)
        d_t = torch.tensor(d, dtype=torch.float).to(self.device)

        curr_emb = self.encoder(s_t, self.edge_index)
        curr_q = self.q_net(curr_emb).gather(1, a_t.unsqueeze(-1))
        
        next_emb = self.encoder(sn_t, self.edge_index)
        next_q = self.target_net(next_emb).max(1)[0].detach()
        expected_q = r_t + (self.gamma * next_q * (1 - d_t))
        
        loss = F.mse_loss(curr_q.squeeze(), expected_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    