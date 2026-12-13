from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer, PreTrainedModel
from transformers import pipeline
import torch

# Loss function sequences
# Training Neural network

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda")
model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype = torch.bfloat16,
                                             device_map="mps")

training_prompt= [
    {
        "role":"user",
        "content": "Who to subscribe to on youtube form ML?"
    },
    {
        "role":"assistant",
        "content":"Subscribe to"
    }
]

target_response = "Neural breakdown with Saran Mallick"

test_tokenized = tokenizer.apply_chat_template(
    conversation=training_prompt,
    continue_final_message=True,
    return_tensors="pt"
).to(device=device)

print(test_tokenized)
test_out = model.generate(test_tokenized["input_ids"], max_new_tokens=10)
print(tokenizer.batch_decode(test_out, skip_special_tokens=True)[0])