import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from dotenv import load_dotenv
load_dotenv()

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
cache_dir = "./qwen-0.5b-instruct-cache"

print("Downloading/Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)

print("Downloading/Loading model...")
# Using device_map="auto" to automatically use GPU if available, and torch.float16 or bfloat16 for speed/memory efficiency.
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    cache_dir=cache_dir,
    device_map="auto",
    torch_dtype="auto" 
)

# Save the model and tokenizer directly to the current working directory
local_save_path = "./qwen-0.5b-local"
print(f"Saving model and tokenizer to '{local_save_path}'...")
tokenizer.save_pretrained(local_save_path)
model.save_pretrained(local_save_path)

print("\n" + "="*50)
print("Chat Session Started!")
print("Type 'exit' or 'quit' to end the conversation.")
print("="*50 + "\n")

# Initialize conversation history with a system message
messages = [
    {"role": "system", "content": "You are a helpful, respectful, and honest assistant."}
]

while True:
    try:
        user_input = input("You: ")
    except (KeyboardInterrupt, EOFError):
        print("\nExiting chat...")
        break

    if user_input.strip().lower() in ['exit', 'quit']:
        print("Goodbye!")
        break
        
    if not user_input.strip():
        continue

    # 1. Add user message to history
    messages.append({"role": "user", "content": user_input})

    # 2. Format the prompt using the model's specific chat template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # 3. Tokenize input and move to the same device as the model (e.g., GPU/CPU)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # 4. Generate the response
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # 5. Extract only the newly generated tokens (ignore the prompt tokens)
    input_length = model_inputs.input_ids.shape[1]
    generated_ids = generated_ids[:, input_length:]
    
    # 6. Decode the newly generated tokens
    response = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    print(f"\nQwen: {response}\n")
    
    # 7. Add assistant response to history to maintain context
    messages.append({"role": "assistant", "content": response})
