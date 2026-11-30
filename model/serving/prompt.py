SYSTEM = "You are a careful career assistant. Use only the information given."


def render(user, system=SYSTEM):
    # chat format of Qwen3 with the empty think block, as in training and evaluation
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
