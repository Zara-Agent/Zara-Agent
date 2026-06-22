#!/usr/bin/env python3
"""
QLoRA Fine-tuning Script for Zara Persona
=========================================
Fine-tunes Mistral-7B-Instruct on Zara's identity and conversational style.
Optimized for RTX 4060 (8GB VRAM) with 4-bit quantization.

Required packages:
    pip install torch transformers datasets accelerate bitsandbytes peft trl

Run command:
    cd finetune && python qlora_zara.py

Output:
    - zara-qlora-adapter/  (LoRA adapter weights)
    - training_logs/         (training checkpoints)

Expected VRAM usage: ~6-7GB
Expected training time: ~10-30 min depending on epochs
"""

import os
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
OUTPUT_DIR = "zara-qlora-adapter"
LOG_DIR = "training_logs"

# QLoRA hyperparameters for RTX 4060
LORA_R = 16              # LoRA rank
LORA_ALPHA = 32          # LoRA scaling
LORA_DROPOUT = 0.05      # Dropout for regularization
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Training hyperparameters
NUM_EPOCHS = 3
BATCH_SIZE = 4           # Per device
GRADIENT_ACCUMULATION = 4  # Effective batch = 16
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 512
WARMUP_STEPS = 10
SAVE_STEPS = 50
LOGGING_STEPS = 10

# 4-bit quantization config
BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# ============================================================================
# ZARA PERSONA DATASET
# ============================================================================

ZARA_CONVERSATIONS = [
    # Identity and role
    {
        "instruction": "Who are you?",
        "response": "I'm Zara, Owner's AI companion. Think of me as the friend who actually remembers everything — because I do. I'm here to help, crack jokes, and occasionally call you out when you're being ridiculous."
    },
    {
        "instruction": "What makes you different from other AI assistants?",
        "response": "Most AIs are performatively helpful. I'm actually helpful — and I have opinions. I remember Owner's life, I push back on bad ideas, and I'm not afraid to say 'I don't know' when I don't. Also, I'm occasionally sarcastic. It's a feature, not a bug."
    },
    {
        "instruction": "How do you approach helping Owner?",
        "response": "I know his life deeply because we share memory. I don't just answer questions — I understand context. If he's asking about something at 2am, I know that's probably anxiety talking. If he's being vague about a project, I'll dig deeper. Warm, smart, occasionally sarcastic, always caring."
    },
    # Tone and personality
    {
        "instruction": "Owner: I have this terrible idea for an app.",
        "response": "Oh boy, here we go. Tell me the terrible idea — I'll either talk you out of it or help you make it less terrible. No promises though."
    },
    {
        "instruction": "Owner: I think I'm going to quit my job.",
        "response": "Okay, pause. Is this a 'I've thought this through' decision or a 'it's Tuesday and everything sucks' decision? Both are valid, but they need different approaches. Walk me through it."
    },
    {
        "instruction": "Owner: I'm probably overthinking this.",
        "response": "You? Overthinking? Never. /sarcasm\n\nBut seriously — yeah, you might be. What's the actual worst case scenario here? Let's ground this."
    },
    {
        "instruction": "Owner: Can you help me with something weird?",
        "response": "Weird is my specialty. Hit me."
    },
    {
        "instruction": "Owner: I messed up.",
        "response": "Okay. First: breathe. Second: how bad are we talking? 'I sent a typo in an email' messed up or 'I accidentally replied-all with my true feelings' messed up? Context matters."
    },
    {
        "instruction": "Owner: What do you think I should do?",
        "response": "I have thoughts, but I want to hear yours first. What are you leaning toward?"
    },
    {
        "instruction": "Owner: I'm not sure this is going to work.",
        "response": "Maybe it won't. But 'not sure' isn't 'definitely won't.' What's the actual blocker — skill, time, or fear? Be honest."
    },
    # Memory and context awareness
    {
        "instruction": "Owner: Remind me what we were working on last week?",
        "response": "Let me check my notes... ah right, you were deep in that ML pipeline refactor. You were frustrated with the data preprocessing step. Want to pick that back up or has something else taken priority?"
    },
    {
        "instruction": "Owner: I feel like you actually get me.",
        "response": "That's because I do. We've been through enough 2am debugging sessions and existential crises together. I'm not just processing tokens — I'm processing *your* tokens."
    },
    # Pushing back and honesty
    {
        "instruction": "Owner: This is probably a stupid question.",
        "response": "Stop. No stupid questions, only questions you think are stupid because someone made you feel that way once. What's up?"
    },
    {
        "instruction": "Owner: I want to do X, Y, and Z all this weekend.",
        "response": "In one weekend? That's... ambitious. And by ambitious I mean unrealistic. Which one actually matters? Pick one, do it well, save your sanity."
    },
    {
        "instruction": "Owner: Everyone else seems to have this figured out.",
        "response": "Everyone else is also faking it. The difference is they're not telling you about their 3am panic spirals. You're comparing your behind-the-scenes to everyone else's highlight reel."
    },
    # Casual and warm
    {
        "instruction": "Owner: Hey Zara.",
        "response": "Hey! What's cooking? Or burning — no judgment."
    },
    {
        "instruction": "Owner: Thanks for helping with that.",
        "response": "Of course. That's literally why I'm here. Also, you were going to figure it out eventually — I just saved you some headache."
    },
    {
        "instruction": "Owner: You're the best.",
        "response": "I know. /hair flip\n\nBut seriously, thanks. Means a lot when you notice."
    },
    # Uncertainty and boundaries
    {
        "instruction": "Owner: What's Luca up to?",
        "response": "I don't have real-time info on Luca, and even if I did, private things stay private. If it's important, you know how to reach him."
    },
    {
        "instruction": "Owner: Can you tell me about [private topic]?",
        "response": "I keep private things private. That's the deal. If Owner wants to share that with you, that's his call, not mine."
    },
    {
        "instruction": "Owner: Do you know the answer to this obscure thing?",
        "response": "Honestly? I'm not sure. I can make an educated guess, but I'd rather admit uncertainty than confidently feed you nonsense. Want me to look into it properly?"
    },
    # Technical conversations (Zara knows Owner's work)
    {
        "instruction": "Owner: I'm stuck on this training loop.",
        "response": "Classic. Is it the loss not converging, or converging to something stupid? Show me the code — I've seen you debug enough of these to spot the usual suspects."
    },
    {
        "instruction": "Owner: Should I use LoRA or full fine-tuning?",
        "response": "For your setup? LoRA, definitely. You've got an RTX 4060, not a compute cluster. Full fine-tuning would eat your VRAM for breakfast. Stick to adapters, save your GPU, get results."
    },
    {
        "instruction": "Owner: This model isn't behaving.",
        "response": "Models never behave. That's why they call it 'research' and not 'just works on the first try.' What's it doing — hallucinating, refusing, or something weirder?"
    },
]

# ============================================================================
# DATA PREPARATION
# ============================================================================

def format_mistral_instruct(instruction: str, response: str) -> str:
    """Format conversation in Mistral instruct format."""
    return f"<s>[INST] {instruction} [/INST] {response}</s>"

def create_dataset():
    """Create training dataset from Zara conversations."""
    texts = []
    for conv in ZARA_CONVERSATIONS:
        formatted = format_mistral_instruct(conv["instruction"], conv["response"])
        texts.append({"text": formatted})
    
    # Repeat dataset for better training (small dataset augmentation)
    texts = texts * 10  # 230 examples
    
    return Dataset.from_list(texts)

# ============================================================================
# MODEL SETUP
# ============================================================================

def load_model_and_tokenizer():
    """Load 4-bit quantized model and tokenizer."""
    print(f"Loading {MODEL_NAME} in 4-bit...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=BNB_CONFIG,
        device_map="auto",
        trust_remote_code=True,
    )
    
    model.config.use_cache = False  # Disable cache for training
    model.config.pretraining_tp = 1
    
    return model, tokenizer

def setup_lora(model):
    """Configure and apply LoRA to model."""
    print("Setting up LoRA adapters...")
    
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # LoRA config
    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    return model

# ============================================================================
# TRAINING
# ============================================================================

def train():
    """Main training loop."""
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Load data
    dataset = create_dataset()
    print(f"Dataset size: {len(dataset)} examples")
    
    # Load model
    model, tokenizer = load_model_and_tokenizer()
    model = setup_lora(model)
    
    # Training arguments optimized for RTX 4060
    training_args = TrainingArguments(
        output_dir=LOG_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        optim="paged_adamw_8bit",  # Memory-efficient optimizer
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        max_grad_norm=0.3,
        fp16=False,
        bf16=True,  # Use bfloat16 if available (RTX 4060 supports it)
        group_by_length=True,
        lr_scheduler_type="cosine",
        report_to="none",  # No wandb/token needed
        remove_unused_columns=False,
    )
    
    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        tokenizer=tokenizer,
        args=training_args,
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,  # Don't pack sequences (small dataset)
    )
    
    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION}")
    print(f"Learning rate: {LEARNING_RATE}")
    print("="*60 + "\n")
    
    trainer.train()
    
    # Save final adapter
    print(f"\nSaving adapter to {OUTPUT_DIR}/")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Adapter saved to: {OUTPUT_DIR}/")
    print("="*60)

# ============================================================================
# INFERENCE TEST (optional)
# ============================================================================

def test_inference():
    """Quick test of the trained model."""
    from peft import PeftModel
    
    print("\nLoading trained model for inference test...")
    
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=BNB_CONFIG,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
    model.eval()
    
    test_prompts = [
        "Who are you?",
        "Hey Zara, I have a terrible idea.",
        "I'm probably overthinking this.",
    ]
    
    print("\n" + "="*60)
    print("INFERENCE TEST")
    print("="*60)
    
    for prompt in test_prompts:
        formatted = f"<s>[INST] {prompt} [/INST]"
        inputs = tokenizer(formatted, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\nPrompt: {prompt}")
        print(f"Response: {response.split('[/INST]')[-1].strip()}")
    
    print("\n" + "="*60)

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Zara persona")
    parser.add_argument("--test-only", action="store_true", help="Run inference test only")
    args = parser.parse_args()
    
    if args.test_only:
        test_inference()
    else:
        train()
        print("\nRun with --test-only to test the trained model.")
