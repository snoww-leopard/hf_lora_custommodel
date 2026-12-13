import json
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer, PreTrainedModel
from transformers import pipeline
from torch.optim import AdamW # Adam w optimizer. Its role to apply gradient descent update on param
import torch 
import torch.nn as nn

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda")
model_id = "./Llama-3.2-1B-Instruct_local_trained"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype = torch.bfloat16,
                                             device_map=device)

testing_prompt= [
    {
        "role":"user",
        "content": "How to set permission for docker sock"
    },
    {
        "role":"assistant",
        "content":"To set docker sock permission, follow,"
    }
]

print("############## Op from finetuning model")
test_tokenized = tokenizer.apply_chat_template(testing_prompt, continue_final_message=True, return_tensors="pt").to(device=device)
test_out = model.generate(test_tokenized["input_ids"], max_new_tokens=200)
print(tokenizer.batch_decode(test_out, skip_special_tokens=True)[0])