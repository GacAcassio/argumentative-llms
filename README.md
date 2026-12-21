# Argumentative LLMs
This is the oficial code repository for the paper "[Argumentative Large Language Models for Explainable and Contestable Claim Verification](https://arxiv.org/abs/2405.02079)". Argumentative LLMs (ArgLLMs) augment large language models with a formal reasoning layer based on computational argumentation. This approach enables ArgLLMs to generate structured and faithful explanations of their reasoning, while also allowing users to challenge and correct any identified issues.

## Getting Started
To run the main experiments, please follow these steps:
1. Install the required dependencies in requirements.txt. Note that, depending on the versions of HuggingFace models you use, you may need to update the `transformers` library to a more recent version.
1. Run experiments using the `python3 main.py <OPTIONS>` command. For the list of available options, please run `python3 main.py -h`

## Newer models
This branch runs the original ArgLLM pipeline with newer open models. It requires Transformers v5 and `mistral-common` (see `requirements.txt`; the versions used in the paper are listed under Reproducibility Information below). The models are loaded in BF16 on a single 80 GB GPU (e.g. an H100):

| Model | Role | Command |
| --- | --- | --- |
| Ministral 3 14B Instruct | Family control (Mistral) | `python3 main.py --model-name mistralai/Ministral-3-14B-Instruct-2512 --quantization none` |
| Qwen3.8-27B | Primary high-performance model | `python3 main.py --model-name Qwen/Qwen3.8-27B --quantization none` |
| Gemma 4 31B | Third model family | `python3 main.py --model-name google/gemma-4-31B-it --quantization none` |

Notes:
- Reasoning ("thinking") modes are always disabled: `enable_thinking=False` is passed to every chat template, so Qwen3.8 answers after an empty `<think></think>` block and Gemma 4 after an empty thought channel. Ministral 3 Instruct has no reasoning mode.
- All three are vision-language checkpoints and are loaded with `AutoModelForImageTextToText`, but only text is used.
- Ministral 3 is distributed in FP8 and is dequantised to BF16 on load (about 31.5 GB), so it must be run with `--quantization none`. Qwen3.8 and Gemma 4 can also be run with `--quantization 8bit`/`4bit` on smaller GPUs.
- The CLI sampling settings (`--temperature`, `--top-p`) apply to every model, so the models are compared under the same settings rather than each model's recommended ones; each model's own `generation_config.json` still sets `top_k` (20 for Qwen3.8, 64 for Gemma 4).

## Reproducibility Information
The experiments in our paper were run using the package versions in `requirements.txt` on a locally customized distribution of `Ubuntu 22.04.2`. The used machine was equipped with two RTX 4090 24GB GPUs and an Intel(R) Xeon(R) w5-2455X processor.

## Acknowledgements
We thank Nico Potyka and the other contributors to the [Uncertainpy](https://github.com/nicopotyka/Uncertainpy) package, which we adapted for use in our code.

## Citation
If you find our paper and code useful, please consider citing the original work:

```
@article{freedman-2025-argumentative-llms,
    title={Argumentative Large Language Models for Explainable and Contestable Claim Verification},
    volume={39}, url={https://ojs.aaai.org/index.php/AAAI/article/view/33637},
    DOI={10.1609/aaai.v39i14.33637},
    abstractNote={The profusion of knowledge encoded in large language models (LLMs) and their ability to apply this knowledge zero-shot in a range of settings makes them promising candidates for use in decision-making. However, they are currently limited by their inability to provide outputs which can be faithfully explained and effectively contested to correct mistakes. In this paper, we attempt to reconcile these strengths and weaknesses by introducing argumentative LLMs (ArgLLMs), a method for augmenting LLMs with argumentative reasoning. Concretely, ArgLLMs construct argumentation frameworks, which then serve as the basis for formal reasoning in support of decision-making. The interpretable nature of these argumentation frameworks and formal reasoning means that any decision made by ArgLLMs may be explained and contested. We evaluate ArgLLMs’ performance experimentally in comparison with state-of-the-art techniques, in the context of the decision-making task of claim verification. We also define novel properties to characterise contestability and assess ArgLLMs formally in terms of these properties.},
    number={14},
    journal={Proceedings of the AAAI Conference on Artificial Intelligence},
    author={Freedman, Gabriel and Dejl, Adam and Gorur, Deniz and Yin, Xiang and Rago, Antonio and Toni, Francesca},
    year={2025},
    month={Apr.},
    pages={14930-14939}
}
```
