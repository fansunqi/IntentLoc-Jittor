"""Shared constants: special tokens, prompts and chat templates."""

IGNORE_INDEX = -100
DEFAULT_IMAGE_TOKEN = "<image>"

# The VLM is asked to emit a single *placeholder token* whose last-layer hidden
# state is used as the intent-level semantic query q^(0) (Section 4 of the
# paper). The token strings are kept identical to the released tokenizer.
PLACEHOLDER_START_TOKEN = "<|pointer_start|>"
PLACEHOLDER_TOKEN = "<|pointer_pad|>"
PLACEHOLDER_END_TOKEN = "<|pointer_end|>"
RECIPIENT_TOKEN = "<|recipient|>"
END_OF_TURN_TOKEN = "<|diff_marker|>"

ADDITIONAL_SPECIAL_TOKENS = [
    RECIPIENT_TOKEN,
    END_OF_TURN_TOKEN,
    PLACEHOLDER_START_TOKEN,
    PLACEHOLDER_END_TOKEN,
    PLACEHOLDER_TOKEN,
]

GROUNDING_SYSTEM_MESSAGE = (
    "You are a GUI agent. Given a screenshot of the current GUI and a human instruction, "
    "your task is to locate the screen element that corresponds to the instruction. "
    "You should output a PyAutoGUI action that performs a click on the correct position. "
    "To indicate the click location, we will use some special tokens, which is used to "
    "refer to a visual patch later. For example, you can output: "
    "pyautogui.click(<your_special_token_here>)."
)

# Assistant prefix appended at inference time. The placeholder is given in the
# prompt, so a single backbone forward pass yields the semantic query.
ASSISTANT_PLACEHOLDER_PREFIX = (
    f"<|im_start|>assistant{RECIPIENT_TOKEN}os\n"
    f"pyautogui.click({PLACEHOLDER_START_TOKEN}{PLACEHOLDER_TOKEN}{PLACEHOLDER_END_TOKEN})"
)

CHAT_TEMPLATE = (
    "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}"
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n"
    "{% else %}{% for content in message['content'] %}"
    "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}"
    "{% set image_count.value = image_count.value + 1 %}"
    "{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}"
    "<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif content['type'] == 'video' or 'video' in content %}"
    "{% set video_count.value = video_count.value + 1 %}"
    "{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}"
    "<|vision_start|><|video_pad|><|vision_end|>"
    "{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

ASSISTANT_TEMPLATE = (
    "{% for message in messages %}{{'<|im_start|>' + message['role']}}"
    "{% if 'recipient' in message %}<|recipient|>{{ message['recipient'] }}{% endif %}"
    "{{'\n' + message['content'][0]['text']}}"
    "{% if 'end_turn' in message and message['end_turn'] %}{{'<|diff_marker|>\n'}}"
    "{% else %}{{'<|im_end|>\n'}}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant<|recipient|>' }}{% endif %}"
)

# Click / drag actions whose normalized coordinates are replaced by placeholders.
ACTION_PATTERNS_XY = [
    r"x=([0-9.]+), y=([0-9.]+)",
    r"from_coord=\[([0-9.]+), ([0-9.]+)\], to_coord=\[([0-9.]+), ([0-9.]+)\]",
]

# Referring-expression grounding on natural images (IntentLoc-Embodied).
REG_SYSTEM_MESSAGE = (
    "You are an embodied visual grounding agent. Given an image and a referring "
    "expression, locate the object region described by the expression. Indicate "
    "the location with the provided visual pointer token."
)
