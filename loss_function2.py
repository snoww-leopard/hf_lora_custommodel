### THis is working and correct code
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer, PreTrainedModel
from transformers import pipeline
import torch
from torch.optim import AdamW
import torch.nn as nn

# Loss function sequences
# Training Neural network
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda")
model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype = torch.bfloat16,
                                             device_map="mps")

sentence = ["Subscribe to Neural Breakdown with Saran mallick"]
tokenized = tokenizer(sentence, return_tensors="pt")["input_ids"]
print(tokenized)
print(tokenizer.batch_decode(tokenized))

input_ids = tokenized[:, :-2] # Start to end -2
target_ids = tokenized[:, 1:] # (start + 1 ) to end

print(input_ids)
print(target_ids)

prompt = [
    {
        "role":"user", "content":"Capital of India?"
    },
    {
        "role":"assitant", "content":"Capital:"
    }
    ]
answer = "New Delhi"

chat_template = tokenizer.apply_chat_template(prompt, continue_final_message=True, tokenize=False)
print(chat_template)

full_response_text = chat_template + " " + answer + tokenizer.eos_token
print(full_response_text)

tokenized = tokenizer(full_response_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
print(tokenized)

input_ids = tokenized[:, :-1]
target_ids = tokenized[:,1:]

print(input_ids)
print(target_ids)
print(target_ids.shape)

# tokenize the ans
ans_tokenized = tokenizer([" " + answer], add_special_tokens=False, return_tensors="pt")["input_ids"]
print(ans_tokenized)



labels_tokenized = tokenizer([" " + answer + tokenizer.eos_token],
                             add_special_tokens=False, return_tensors="pt", padding="max_length", padding_side="left",
                             max_length=target_ids.shape[1])["input_ids"]
print(labels_tokenized)

labels_tokenized_fixed = torch.where(labels_tokenized != tokenizer.pad_token_id, labels_tokenized, -100)
print(labels_tokenized_fixed)
labels_tokenized_fixed[:,-1] = tokenizer.eos_token_id
print(labels_tokenized_fixed)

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

prompt = [
    {"role": "user", "content":"Capital of America?"},
    {"role":"assistant", "content":"Capital:"}
]
answer = ["New Delhi"]

data = generate_input_output_pair(
     prompt=prompt,
     target_responses=answer
)
print("###########################")
print(data["input_ids"])
print(data["target_ids"])

#Loss calculation
def calculate_loss(logits, labels):
    loss_fn = nn.CrossEntropyLoss(reduction='none')
    cross_entropy_loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
    return cross_entropy_loss


out = model(input_ids=data["input_ids"].to(device))
print("here1")
print(out.logits.shape)
print(calculate_loss(out.logits, data["target_ids"].to(device)))

prompt = [
    {
        "role":"user", "content":"Capital of America?"
    },
    {
        "role":"assitant", "content":"Capital:"
    }
    ]
answer = ["Washington"]

data = generate_input_output_pair(
     prompt=prompt,
     target_responses=answer
)

out = model(input_ids=data["input_ids"].to(device))
print("here2")
print(calculate_loss(out.logits, data["target_ids"].to(device)))

