from abc import ABC, abstractmethod

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    FineGrainedFP8Config,
)

from utils import construct_constraint_fun

from openai import OpenAI
import os


class LlmManager(ABC):
    """
    An "interface" for various LLM manager objects.
    """

    @abstractmethod
    def chat_completion(
        self,
        prompt,
        print_result=False,
        seed=None,
        max_new_tokens=128,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.0,
    ):
        pass


class HuggingFaceLlmManager(LlmManager):
    def __init__(
        self,
        model_name,
        cache_dir="argumentative-llm/cache",
        model_args=None,
        input_device="cuda:0",
        quantization="4bit",
        enable_thinking=False,
    ):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
        checkpoint_quantization = getattr(config, "quantization_config", None) or {}
        if not isinstance(checkpoint_quantization, dict):
            checkpoint_quantization = checkpoint_quantization.to_dict()

        if checkpoint_quantization.get("quant_method") == "fp8":
            # Checkpoints shipped in FP8 (e.g. Ministral 3) are dequantised to BF16 on load,
            # as they cannot be re-quantised with bitsandbytes
            if quantization != "none":
                raise ValueError(
                    f"{model_name} is an FP8 checkpoint and is loaded in BF16; "
                    "please run it with --quantization none"
                )
            quantization_config = FineGrainedFP8Config(dequantize=True)
        elif quantization == "4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif quantization == "8bit":
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
            )
        elif quantization == "none":
            quantization_config = None
        else:
            raise ValueError(f"Invalid quantization value {quantization}")

        # Vision-language checkpoints (Ministral 3, Qwen3.8, Gemma 4) are loaded with their
        # multimodal class and used for text only
        model_class = (
            AutoModelForImageTextToText
            if hasattr(config, "vision_config")
            else AutoModelForCausalLM
        )
        self.model = model_class.from_pretrained(
            model_name,
            device_map="auto",
            dtype="auto",
            quantization_config=quantization_config,
            cache_dir=cache_dir,
        )
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        self.input_device = input_device
        # Reasoning ("thinking") modes are disabled by default, see the chat templates of
        # Qwen3.8 and Gemma 4; the flag is ignored by templates without such a mode
        self.enable_thinking = enable_thinking
        # Token IDs of the last full generation, so it can be continued exactly
        self._last_text, self._last_ids = None, None
        # Seed torch from OS entropy so generations also differ between runs
        torch.seed()

    def _encode(self, message, apply_template):
        if apply_template:
            # Tokenise via the chat template itself: re-encoding the rendered text would turn
            # control tokens into plain text for some tokenizers (e.g. mistral-common)
            encoded = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": message}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                enable_thinking=self.enable_thinking,
            )
            return list(encoded["input_ids"])
        if message == self._last_text:
            return list(self._last_ids)
        # The text already contains any special tokens (e.g. from a chat template)
        return self.tokenizer(message, add_special_tokens=False).input_ids

    def chat_completion(
        self,
        message,
        print_result=False,
        seed=None,
        max_new_tokens=128,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.0,
        constraint_prefix=None,
        constraint_options=None,
        constraint_end_after_options=False,
        trim_response=True,
        apply_template=True,
    ):
        # Only reseed when a seed is given explicitly, so sampling differs between calls
        if seed is not None:
            transformers.set_seed(seed)
        prompt_ids = self._encode(message, apply_template)
        prompt = self.tokenizer.decode(prompt_ids)
        if constraint_prefix is not None or constraint_options is not None:
            prefix_allowed_tokens_fn = construct_constraint_fun(
                self.tokenizer,
                len(prompt_ids),
                force_prefix=constraint_prefix,
                force_options=constraint_options,
                end_after_options=constraint_end_after_options,
            )
        else:
            prefix_allowed_tokens_fn = None

        input_ids = torch.tensor([prompt_ids], device=self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                pad_token_id=(
                    self.tokenizer.pad_token_id
                    if self.tokenizer.pad_token_id is not None
                    else self.tokenizer.eos_token_id
                ),
            )[0].tolist()

        generated_ids = output_ids[len(prompt_ids) :]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        full_text = prompt + response

        # Remember the generation without trailing special tokens (EOS, end of turn, padding)
        special_ids = set(self.tokenizer.all_special_ids)
        while output_ids and output_ids[-1] in special_ids:
            output_ids.pop()
        self._last_text, self._last_ids = full_text, output_ids

        if print_result:
            print(full_text, flush=True)

        return response.strip() if trim_response else full_text


class OpenAiLlmManager(LlmManager):
    def __init__(
        self,
        model_name,
    ):
        self.model_name = model_name.split("openai/")[1]
        self.client = OpenAI(api_key=os.environ["OPENAI_KEY"])

    def chat_completion(
        self,
        message,
        print_result=False,
        seed=None,
        max_new_tokens=128,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.0,
        constraint_prefix=None,
        constraint_options=None,
        constraint_end_after_options=False,
        trim_response=True,
        apply_template=True,
    ):
        prompt = message

        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_new_tokens,
            top_p=top_p,
            presence_penalty=repetition_penalty,
            # stop=["\n"],  # stops after generating a new line
            # logit_bias={"2435":20"2431":20},  # gives a better chance for these tokens to appear in the output
        )

        response = completion.choices[0].message.content

        if print_result:
            print(response, flush=True)

        if trim_response:
            response = response.replace(prompt, "").strip()

        return response
