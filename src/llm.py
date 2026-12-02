"""Run a small open LLM on your own computer (CPU is enough, a GPU is faster).

No API key and no account needed: the model is downloaded once from Hugging Face
and runs locally. Used for the prompting experiments (notebook 04) and the LLM
judge (notebook 06).
"""
import re

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # small instruction-tuned model (about 3 GB), runs on a laptop CPU


def load_model(name: str = DEFAULT_MODEL):
    """Download (first time only) and load the model. Returns (model, tokenizer)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")  # left: needed for batch generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if torch.cuda.is_available():
        options = {"device_map": "auto"}
        dtype = torch.float16
    else:  # CPU: float32 is the safe, supported choice
        options = {}
        dtype = torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **options)
    except TypeError:  # older transformers versions call it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **options)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompts, system: str = "", max_new_tokens: int = 8,
             batch_size: int = 8) -> list[str]:
    """Answer every prompt with greedy decoding (same prompt -> same answer). Keeps the input order."""
    import torch
    from tqdm.auto import tqdm

    def chat(prompt):
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    texts = [chat(p) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together = less padding
    answers = [""] * len(texts)
    for start in tqdm(range(0, len(order), batch_size)):
        batch = order[start:start + batch_size]
        inputs = tokenizer([texts[i] for i in batch], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        for i, answer in zip(batch, tokenizer.batch_decode(new_tokens, skip_special_tokens=True)):
            answers[i] = answer.strip()
    return answers


def parse_label(answer: str, labels: list[str]) -> str:
    """First known label mentioned in the answer ('late flight' -> 'late_flight'), else 'invalid'."""
    text = re.sub(r"[\s\-]+", "_", answer.lower())
    positions = {label: text.find(label) for label in labels if label in text}
    return min(positions, key=positions.get) if positions else "invalid"


def parse_grade(answer: str, allowed: str = "012") -> int | None:
    """First digit of the answer if it is an allowed grade, else None."""
    match = re.search(r"\d", answer)
    return int(match.group()) if match and match.group() in allowed else None
