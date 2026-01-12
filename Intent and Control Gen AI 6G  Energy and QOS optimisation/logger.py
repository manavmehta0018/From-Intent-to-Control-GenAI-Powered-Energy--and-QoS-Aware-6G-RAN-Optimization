import pandas as pd
import os
import time
from datetime import datetime

class NetworkLogger:
    def __init__(self, log_dir="results/logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Files for different metrics
        self.rl_log = os.path.join(log_dir, f"rl_performance_{self.start_time}.csv")
        self.intent_log = os.path.join(log_dir, f"intent_transitions_{self.start_time}.csv")

    def log_rl_step(self, episode, step, metrics):
        """
        Logs real-time radio metrics (The Fast Loop).
        metrics: dict containing energy, latency, packet_loss, reward
        """
        metrics['episode'] = episode
        metrics['step'] = step
        metrics['timestamp'] = time.time()
        
        df = pd.DataFrame([metrics])
        df.to_csv(self.rl_log, mode='a', header=not os.path.exists(self.rl_log), index=False)

    def log_intent_change(self, intent_text, config_vector):
        """
        Logs when the LLM updates the CMDP parameters (The Slow Loop).
        config_vector: dict containing w_e, w_q, l_th, pl_th
        """
        entry = {
            'timestamp': datetime.now().isoformat(),
            'intent': intent_text,
            **config_vector
        }
        
        df = pd.DataFrame([entry])
        df.to_csv(self.intent_log, mode='a', header=not os.path.exists(self.intent_log), index=False)