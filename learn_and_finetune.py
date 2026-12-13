import json
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer, PreTrainedModel
from transformers import pipeline
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW # Adam w optimizer. Its role to apply gradient descent update on param
import torch 
import torch.nn as nn

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda")
model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype = torch.bfloat16,
                                             device_map=device)
lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=32,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["q_proj","v_proj"]
)

model = get_peft_model(model=model, peft_config=lora_config)
model.print_trainable_parameters()

# Move this to different Class and folder
def load_and_create_prompt(filename):
    with open(filename, "r") as f:
        datasets = json.load(f)

    prompts_dataset = []
    prompt_entry = [{
        "role":"user",
        "content":""
    }, 
    {
        "role":"assistant",
        "content":""
    }]
    answers = []

    count = 1

    for dataset in datasets["dataset"]:
        if count % 2 != 0:
            prompt_entry[0]["role"] = dataset["role"]
            prompt_entry[0]["content"] = dataset["content"]
            prompt_entry[1]["role"] = datasets["dataset"][count]["role"]
            prompt_entry[1]["content"] = datasets["dataset"][count]["content"]
            answers.append(datasets["dataset"][count]["answer"])
            prompts_dataset.append(prompt_entry)
            prompt_entry = [{
                "role":"user",
                "content":""
            }, 
            {
                "role":"assistant",
                "content":""
            }]
        count = count + 1

    return {
        "prompts": prompts_dataset,
        "answers": answers
    }


# Move this to different class and folder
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

#Loss calculation
def calculate_loss(logits, labels):
    loss_fn = nn.CrossEntropyLoss(reduction='none')
    cross_entropy_loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
    return cross_entropy_loss

def learning_optimizer(data):
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=.01) # The optimizer apply gradient descent update on model parameters

    for _ in range(10):
        out = model(input_ids=data["input_ids"].to(device))
        loss = calculate_loss(out.logits, data["labels"].to(device)).mean()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        print("loss: ", loss.item())

full_datasets = load_and_create_prompt("dataset_finetune_instruction_converted.json")

for i in range(0, len(full_datasets["prompts"])):
    #print(full_datasets["prompts"][i])
    #print(full_datasets["answers"][i])
    data = generate_input_output_pair(prompt=[full_datasets["prompts"][i]], target_responses=[full_datasets["answers"][i]])
    data["input_ids"] = data["input_ids"]
    data["labels"] = data["target_ids"]

    learning_optimizer(data)
    if i == 20:
        break

model.save_pretrained("./Llama-3.2-1B-Instruct_local_trained")
tokenizer.save_pretrained("./Llama-3.2-1B-Instruct_local_trained")

model_id = "./Llama-3.2-1B-Instruct_local_trained"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype = torch.bfloat16,
                                             device_map=device)

testing_prompt= [
    {
        "role":"user",
        "content": "How to search for a specific string inside a file?"
    },
    {
        "role":"assistant",
        "content":"To search a specific string inside a file, follow,"
    }
]

print("############## Op from finetuning model")
test_tokenized = tokenizer.apply_chat_template(testing_prompt, continue_final_message=True, return_tensors="pt").to(device=device)
test_out = model.generate(test_tokenized["input_ids"], max_new_tokens=200)
print(tokenizer.batch_decode(test_out, skip_special_tokens=True)[0])

testing_prompt= [
    {
        "role":"user",
        "content": "How to set permission for docker sock?"
    },
    {
        "role":"assistant",
        "content":"To set docker sock permission, follow this linik,"
    }
]

print("############## Op from finetuning model")
test_tokenized = tokenizer.apply_chat_template(testing_prompt, continue_final_message=True, return_tensors="pt").to(device=device)
test_out = model.generate(test_tokenized["input_ids"], max_new_tokens=200)
print(tokenizer.batch_decode(test_out, skip_special_tokens=True)[0])

testing_prompt= [
    {
        "role":"user",
        "content": "How to check the Linux kernel version"
    },
    {
        "role":"assistant",
        "content":"To check the linux kernel version follow this."
    }
]

print("############## Op from finetuning model")
test_tokenized = tokenizer.apply_chat_template(testing_prompt, continue_final_message=True, return_tensors="pt").to(device=device)
test_out = model.generate(test_tokenized["input_ids"], max_new_tokens=200)
print(tokenizer.batch_decode(test_out, skip_special_tokens=True)[0])



