from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# Load model and tokenizer
model_id = "openai/gpt-oss-20b"

# Create a quantization configuration object
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, # ou load_in_8bit=True pour la 8-bit
    bnb_4bit_quant_type="nf4", # Type de quantification (nf4 recommandé)
    bnb_4bit_compute_dtype=torch.bfloat16, # dtype utilisé pour les calculs
    bnb_4bit_use_double_quant=False, # Utiliser une double quantification pour plus de précision
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    quantization_config=bnb_config # Passez l'objet de configuration de quantification ici
)

tokenizer = AutoTokenizer.from_pretrained(model_id)

# Set the pad token to avoid the attention mask warning
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Generate answer
prompt = "C'est quoi un LLM?"
input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    return_tensors="pt",
    tokenize=True,
).to(model.device)

attention_mask = torch.ones_like(input_ids).to(model.device)

output = model.generate(
    input_ids,
    attention_mask=attention_mask,
    do_sample=True,
    temperature=0.3,
    min_p=0.15,
    repetition_penalty=1.05,
    max_new_tokens=2048,
)

print(tokenizer.decode(output[0], skip_special_tokens=False))