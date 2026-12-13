from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel
from transformers import pipeline
import torch

model_id = "meta-llama/Llama-3.2-1B-Instruct"

# Load the model and tokenizer
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token  # Set the pad token to EOS token
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype=torch.bfloat16,
                                             device_map="auto")

generation_pipeline = pipeline("text-generation", model= model_id, tokenizer= tokenizer, device_map="auto")

# Tokenizers
output = generation_pipeline("Hello how are", max_new_tokens=50, do_sample=False, temperature=1, top_p=1)

print(output[0]['generated_text'])

output = generation_pipeline(["Hello what are you?", "The capital of India is"], max_new_tokens=50, do_sample=False, temperature=1, top_p=1)
#print(output[0]['generated_text'])
#print(output[1]['generated_text'])
print(output)


input_format = ["Hello how are you doing today?", "The capital of India is"]
tokenized = tokenizer(input_format, return_tensors="pt", padding=True).to(model.device)
print(tokenized['input_ids'].shape)
print(tokenized['input_ids'])
print(tokenizer.batch_decode(tokenized['input_ids']))
print(f"attention_mask-{tokenized['attention_mask']}")

#Instruction and prompt chat template
prompt_template = [
    {
        "role":"system",
        "content":""
    },
    {
        "role":"user",
        "content":"where does the sun rises?"
    }
]

tokenizer.pad_token = tokenizer.eos_token
tokenized = tokenizer.apply_chat_template(
    conversation=prompt_template,
    add_generation_prompt=True,
    tokenize=True,
    padding=True,
    return_tensors="pt"
)

print(tokenized)
out = model.generate(**tokenized, max_new_tokens=20)
decoded = tokenizer.batch_decode(out)
print(decoded[0])
out = model.generate(
    input_ids= tokenized["input_ids"],
    attention_mask = tokenized["attention_mask"]
)

decoded = tokenizer.batch_decode(out)
print(decoded[0])

prompt_template = [
    {
        "role":"system",
        "content":""
    },
    {
        "role":"user",
        "content":"where does the sun rises?"
    },
    {
        "role":"assistant",
        "content":"Aye Aye"
    }
]

tokenized.pad_token = tokenizer.eos_token
tokenized = tokenizer.apply_chat_template(
    conversation=prompt_template,
    add_generation_prompt=False,
    continue_final_message=True,
    tokenize=True,
    padding=True,
    return_tensors="pt"
)

print(tokenized)

out = model.generate(
    input_ids= tokenized["input_ids"],
    attention_mask = tokenized["attention_mask"],
    max_new_tokens=100
)

decoded = tokenizer.batch_decode(out)
print(decoded[0])

#Next word prediction 
import torch.nn as nn

#device = "cuda" if torch.cuda.is_available() else "mps"
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda")
text = "Hello how are you today?"
for i in range(10):
    
    input_ids = tokenizer(text, return_tensors="pt").to(device=device)
    out = model(input_ids["input_ids"])
    probability_dist = nn.Softmax()(out.logits[0, -1])
    print(input_ids)
    print(out.logits.shape)

    #print(tokenizer.vocab["Ġyou"]) # getting the id of the word
    #print(tokenizer.convert_ids_to_tokens(649))
    #print(probability_dist[499]). # to check provablity of this word

    #print(tokenizer.vocab["you"])
    #print(tokenizer.vocab["Ġyou"])

    #print(tokenizer(text=":you"))
    #print(tokenizer(text=": you"))

    print(out.logits.argmax(axis=-1))
    print(out.logits.argmax(axis=-1)[0, -1])

    #print(tokenizer.convert_ids_to_tokens(last_index))
    print(tokenizer.decode(out.logits.argmax(axis=-1)[0, -1]))
    text = text + tokenizer.decode(out.logits.argmax(axis=-1)[0, -1])
    print("Generating text..."+ text)

# loss function
sentence = ["Subscribe to Neural Breakdown with AVB"]
tokenized = tokenizer(sentence, return_tensors="pt")["input_ids"]
print(tokenized)
print(tokenizer.batch_decode(tokenized))

