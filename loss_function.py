from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer, PreTrainedModel
from transformers import pipeline
import torch

# Loss function sequences
# Training Neural network

model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype = torch.bfloat16,
                                             device_map="mps")

sentence = ("Subscribe to neural breakdown with AVB")
tokenized = tokenizer(sentence, return_tensors="pt")["input_ids"]
#print(tokenized)
#print(tokenizer.batch_decode(tokenized))

input_ids = tokenized[:, :-1] #(start) to (end - 1)
target_ids = tokenized[:, 1:] #(start + 1) to end

#print(input_ids) 
#print(target_ids)

question = "Capital of India?"
answer = "New Delhi"

prompt = [
    {"role": "user", "content":"Capital of India?"},
    {"role":"assistant", "content":"Capital:"}
]
answer = "New Delhi"

chat_template = tokenizer.apply_chat_template(
    conversation=prompt,
    continue_final_message=True,
    tokenize=False,
)

#print(chat_template)

full_response_text = chat_template + " " + answer + tokenizer.eos_token
print(full_response_text)

tokenized = tokenizer(full_response_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
#print(tokenized)

input_ids = tokenized[:, :-1]
target_ids = tokenized[:, 1:]
print(input_ids) 
print(target_ids)

#tokenized the answer
labels_tokenized = tokenizer([" " + answer], return_tensors="pt")["input_ids"]
print(labels_tokenized)

# tokenized the ans with eot 
labels_tokenized = tokenizer([" "  + answer + tokenizer.eos_token], add_special_tokens=False, return_tensors="pt", padding="max_length",max_length=target_ids.shape[1])["input_ids"]
print(labels_tokenized)

labels_tokenized_fixed_target = torch.where(
    labels_tokenized != tokenizer.pad_token_id, labels_tokenized, -100
)
print(labels_tokenized_fixed_target)

#Loss calculation
def generate_input_output_pair(prompt, target_responses):
    chat_templates = tokenizer.apply_chat_template(prompt, continue_final_message=True, tokenize=False)

    full_response_text = [(chat_templates + " " + target_response + tokenizer.eos_token)
                          for chat_template, target_response in zip(chat_templates, target_responses)]

    input_ids_tokenized = tokenizer(full_response_text, return_tensors="pt", add_special_tokens=False)["input_ids"]


    labels_tokenized = tokenizer([" " + response + tokenizer.eos_token for response in target_responses], add_special_tokens=False,
                                 return_tensors="pt", padding="max_length", max_length=input_ids_tokenized.shape[1])["input_ids"]


    labels_tokenized_fixed = torch.where(labels_tokenized != tokenizer.pad_token_id, labels_tokenized, -100)
    #labels_tokenized_fixed[:,-1] = tokenizer.pad_token_id

    print("----------")
    print(labels_tokenized_fixed)

    input_ids_tokenized_left_shifted = input_ids_tokenized[:,:-1]
    #labels_tokenized_right_shifted = labels_tokenized_fixed[:, 1:]

    #print(labels_tokenized_right_shifted)
    

    attention_mask = input_ids_tokenized_left_shifted != tokenizer.pad_token_id

    return {
        "input_ids":input_ids_tokenized_left_shifted,
        "target_ids":labels_tokenized_fixed
    }

data = generate_input_output_pair(
     prompt=prompt,
     target_responses=["New Delhi"]
)
print("###########################")
print(data["input_ids"])
print(data["target_ids"])

print(tokenizer.batch_decode(data["input_ids"],skip_special_tokens=True)[0])
#print(tokenizer.batch_decode(data["target_ids"], skip_special_tokens=True)[0])

    

