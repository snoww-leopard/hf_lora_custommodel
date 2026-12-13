#This is working one and correct code
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer, PreTrainedModel
import torch
from peft import LoraConfig, get_peft_model
import torch.nn as nn
from torch.optim import AdamW # Adam w optimizer. Its role to apply gradient descent update on param

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda")
model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype = torch.bfloat16,
                                             device_map=device)

# Lora frezes the model param and inject traninable low rank matrix into each attention and feed forward layer

lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=64,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["q_proj","v_proj"]
)

model = get_peft_model(model=model, peft_config=lora_config)
model.print_trainable_parameters()

#Loss calculation
def calculate_loss(logits, labels):
    loss_fn = nn.CrossEntropyLoss(reduction='none')
    cross_entropy_loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
    return cross_entropy_loss

#Generate input output pair
def generate_input_output_pair(prompt, target_responses):
    chat_templates = tokenizer.apply_chat_template(prompt, continue_final_message=True, tokenize=False)
    print(chat_templates)

    #full_response_text = chat_templates + " " + target_responses + tokenizer.eos_token
    full_response_text = "".join(chat_templates) + " " + "".join(target_responses) + tokenizer.eos_token


    tokenized = tokenizer(full_response_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    print(tokenized)
    input_ids = tokenized[:, :-1]
    target_ids = tokenized[:,1:]

    labels_tokenized = tokenizer([" " + "".join(target_responses) + tokenizer.eos_token],
                             add_special_tokens=False, return_tensors="pt", padding="max_length", padding_side="left",
                             max_length=target_ids.shape[1])["input_ids"]
    print(labels_tokenized)

    labels_tokenized_fixed = torch.where(labels_tokenized != tokenizer.pad_token_id, labels_tokenized, -100)
    print(labels_tokenized_fixed)
    labels_tokenized_fixed[:,-1] = tokenizer.eos_token_id
    print(labels_tokenized_fixed)

    return {
            "input_ids":input_ids,
            "target_ids":labels_tokenized_fixed
        }
training_prompt1= [
    {
        "content": "Which channel to subscribe on youtube form ML?",
        "role":"user"
    },
    {
        "content":"Subscribe to",
        "role":"assistant"
    }
]

target_response = "Neural breakdown with Saran Mallick's channel"

data = generate_input_output_pair(prompt=[training_prompt1], target_responses=[target_response])
data["input_ids"] = data["input_ids"]
data["labels"] = data["target_ids"]

print(data["input_ids"])
print(data["labels"])

optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=.01) # The optimizer apply gradient descent update on model parameters

for _ in range(10):
    out = model(input_ids=data["input_ids"].to(device))
    loss = calculate_loss(out.logits, data["labels"].to(device)).mean()

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    print("loss: ", loss.item())

print("############## Op from finetuning model")
test_tokenized = tokenizer.apply_chat_template(training_prompt1, continue_final_message=True, return_tensors="pt").to(device=device)
test_out = model.generate(test_tokenized["input_ids"], max_new_tokens=20)
print(tokenizer.batch_decode(test_out, skip_special_tokens=True)[0])

training_prompt= [
    {
        "role":"user",
        "content": "My azure devops agent service went down. How to restart Azure devops agent service?"
    },
    {
        "role":"assistant",
        "content":"Here is the reference from :"
    }
]

target_response = "https://confluencecloud.contoso.com/pages/howto/azuredevops\nIf you prefer managing background processes natively, Azure DevOps registers itself as a standard systemd service. You can trigger a restart directly via systemctl:\n# Restart the agent service directly\nsudo systemctl restart vsts.agent.*\n\n"

data = generate_input_output_pair(prompt=[training_prompt], target_responses=[target_response])
data["input_ids"] = data["input_ids"]
data["labels"] = data["target_ids"]

print(data["input_ids"])
print(data["labels"])

optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=.01) # The optimizer apply gradient descent update on model parameters

for _ in range(10):
    out = model(input_ids=data["input_ids"].to(device))
    loss = calculate_loss(out.logits, data["labels"].to(device)).mean()

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    print("loss: ", loss.item())

print("############## Op from finetuning model")
test_tokenized = tokenizer.apply_chat_template(training_prompt1, continue_final_message=True, return_tensors="pt").to(device=device)
test_out = model.generate(test_tokenized["input_ids"], max_new_tokens=200)
print(tokenizer.batch_decode(test_out, skip_special_tokens=True)[0])