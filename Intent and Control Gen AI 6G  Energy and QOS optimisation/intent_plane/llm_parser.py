import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import re

class IntentOrchestrator:
    def __init__(self, model_path="meta-llama/Llama-3-8B-Instruct"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto"
        )
        self.system_prompt = (
            "You are a 6G Network Semantic Orchestrator. Translate operator intent "
            "into a JSON vector: {'w_e': float, 'w_q': float, 'l_th': int, 'pl_th': float}. "
            "w_e: energy weight (0-1), w_q: QoS weight (0-1), l_th: latency limit (ms), "
            "pl_th: packet loss limit (0-1)."
        )

    def parse_intent(self, user_text):
        prompt = f"{self.system_prompt}\nIntent: {user_text}\nJSON Output:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=64)
            response = self.tokenizer.decode(output[0], skip_special_tokens=True)
            
        return self._extract_json(response)

    def _extract_json(self, text):

        match = re.search(r'\{.*\}', text)
        if match:

            params = eval(match.group())
            params['w_e'] = max(0.0, min(1.0, params.get('w_e', 0.5)))
            params['w_q'] = max(0.0, min(1.0, params.get('w_q', 0.5)))
            return params
        return {"w_e": 0.5, "w_q": 0.5, "l_th": 50, "pl_th": 0.02} 