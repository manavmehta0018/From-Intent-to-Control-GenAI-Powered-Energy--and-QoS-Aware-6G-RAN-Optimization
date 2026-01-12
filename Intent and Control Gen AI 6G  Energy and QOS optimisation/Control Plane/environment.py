import numpy as np
import socket
import json

class RANEnv:
    def __init__(self, node_count=64):
        self.node_count = node_count
        self.state_dim = 6  
        self.action_space = 27 
        
    def reset(self):

        return np.zeros((self.node_count, self.state_dim))

    def step(self, actions, weights):
        
        w_e, w_q, l_th, pl_th = weights
        
        energy_cost = -w_e * np.sum(current_energy)
        
        qos_penalty = 0
        for i in range(self.node_count):
            loss_viol = max(0, packet_loss[i] - pl_th)
            lat_viol = max(0, latency[i] - l_th)
            qos_penalty -= w_q * (loss_viol + 5.0 * lat_viol) # zeta=5.0
            
        reward = energy_cost + qos_penalty
        return s_next, reward, done, info