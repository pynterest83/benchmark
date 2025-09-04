import json
import os
import shutil

def simple_template_formatter(template, prefix, suffix, **kwargs):
    """A simple formatter for templates with placeholders like {prefix} and {suffix}."""
    return template.format(prefix=prefix, suffix=suffix)

def starcoder2_template_formatter(template, prefix, suffix, snippets, **kwargs):
    """Formatter for the StarCoder2 template."""
    other_files = ""
    if snippets:
        snippet_contents = [s.get('content') or s.get('retrieved_chunk', '') for s in snippets]
        other_files = "<file_sep>" + "<file_sep>".join(snippet_contents) + "<file_sep>"
    
    return template.format(prefix=prefix, suffix=suffix, other_files=other_files)

def codegeex_template_formatter(template, prefix, suffix, snippets, filepath, language, **kwargs):
    """Formatter for the CodeGeeX template."""
    references = ""
    if snippets:
        reference_parts = []
        for snippet in snippets:
            path = snippet.get('filename', 'unknown_file')
            content = snippet.get('content') or snippet.get('retrieved_chunk', '')
            reference_parts.append(f"###PATH:{path}\n{content}")
        references = "###REFERENCE:\n" + "\n###REFERENCE:\n".join(reference_parts)

    base_template = template['base_template'].format(
        filepath=filepath,
        language=language,
        suffix=suffix,
        prefix=prefix
    )
    
    return template['main'].format(
        references=references,
        base_template=base_template
    )

def gpt_template_formatter(template, prefix, suffix, **kwargs):
    """Formatter for the GPT autocomplete template."""
    return template.format(prefix=prefix, suffix=suffix)

def hole_filler_template_formatter(template, prefix, suffix, **kwargs):
    """Formatter for the Hole Filler template."""
    system_msg = template['system_msg']
    query = f"<QUERY>\n{prefix}{{FILL_HERE}}{suffix}\n</QUERY>"
    task = "TASK: Fill the {{FILL_HERE}} hole. Answer only with the CORRECT completion, and NOTHING ELSE. Do it now.\n<COMPLETION>"
    return f"{system_msg}\n\n{query}\n{task}"

MODEL_CONFIGS = {
    "QwenCoder": {
        "template": "<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>",
        "stop_tokens": ["<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<|im_start|>", "<|im_end|>"]
    },
    "StableCode": {
        "template": "<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>",
        "stop_tokens": ["<fim_prefix>", "<fim_suffix>", "<fim_middle>", "<file_sep>", "<|endoftext|>", "</fim_middle>", "</code>"]
    },
    "SeedCoder": {
        "template": "<[fim-prefix]>{prefix}<[fim-suffix]>{suffix}<[fim-middle]>",
        "stop_tokens": ["<[end of sentence]>", "<[fim-prefix]>", "<[fim-middle]>", "<[fim-suffix]>", "<[PAD TOKEN]>", "<[SEP TOKEN]>", "<[begin of sentence]>"]
    },
    "Codestral": {
        "template": "[SUFFIX]{suffix}[PREFIX]{prefix}",
        "stop_tokens": ["[PREFIX]", "[SUFFIX]"]
    },
    "CodeGemma": {
        "template": "<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>",
        "stop_tokens": ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_separator|>", "<end_of_turn>", "<eos>"]
    },
    "CodeLlama": {
        "template": "<PRE> {prefix} <SUF>{suffix} <MID>",
        "stop_tokens": ["<PRE>", "<SUF>", "<MID>", "<EOT>"]
    },
    "DeepSeek": {
        "template": "<｜fim begin｜>{prefix}<｜fim hole｜>{suffix}<｜fim end｜>",
        "stop_tokens": ["<｜fim begin｜>", "<｜fim hole｜>", "<｜fim end｜>", "//", "<｜end of sentence｜>"]
    },
    "StarCoder2": {
        "template": "{other_files}<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>",
        "formatter": starcoder2_template_formatter,
        "stop_tokens": ["<fim_prefix>", "<fim_suffix>", "<fim_middle>", "<file_sep>", "<|endoftext|>"]
    },
    "CodeGeeX": {
        "template": {
            "main": "<|user|>\n{references}\n{base_template}<|assistant|>\n",
            "base_template": "###PATH:{filepath}\n###LANGUAGE:{language}\n###MODE:BLOCK\n<|code_suffix|>{suffix}<|code_prefix|>{prefix}<|code_middle|>"
        },
        "formatter": codegeex_template_formatter,
        "stop_tokens": ["<|user|>", "<|code_suffix|>", "<|code_prefix|>", "<|code_middle|>", "<|assistant|>", "<|endoftext|>"]
    },
    "GPT": {
        "template": "```\n{prefix}[BLANK]{suffix}\n```\n\nFill in the blank to complete the code block. Your response should include only the code to replace [BLANK], without surrounding backticks.",
        "formatter": gpt_template_formatter,
        "stop_tokens": ["\n"]
    },
    "HoleFiller": {
        "template": {
            "system_msg": "You are a HOLE FILLER. You are provided with a file containing holes, formatted as '{{HOLE_NAME}}'. Your TASK is to complete with a string to replace this hole with, inside a <COMPLETION/> XML tag, including context-aware indentation, if needed.  All completions MUST be truthful, accurate, well-written and correct."
        },
        "formatter": hole_filler_template_formatter,
        "stop_tokens": ["</COMPLETION>"]
    }
}

def convert_dataset_for_models(input_files, base_output_dir):
    """
    Converts datasets for multiple languages to FIM format for multiple models.
    """
    for model_name, config in MODEL_CONFIGS.items():
        print(f"Processing for model: {model_name}")
        
        output_dir = os.path.join(base_output_dir, model_name)
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        
        config_file = os.path.join(output_dir, 'config.json')

        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump({
                "template": config["template"],
                "stop_tokens": config["stop_tokens"]
            }, f, indent=4, ensure_ascii=False)

        for lang, input_file in input_files.items():
            if not os.path.exists(input_file):
                print(f"Warning: Input file for {lang} not found at {input_file}. Skipping.")
                continue

            print(f"  - Converting for language: {lang}")
            output_file = os.path.join(output_dir, f'{lang}.jsonl')
            
            # Convert dataset for the current language
            try:
                with open(input_file, 'r', encoding='utf-8') as infile, \
                     open(output_file, 'w', encoding='utf-8') as outfile:
                    
                    for i, line in enumerate(infile):
                        try:
                            data = json.loads(line)
                            prefix = data.get('prompt', '')
                            suffix = data.get('right_context', '')
                            middle = data.get('groundtruth', '')
                            
                            formatter = config.get("formatter", simple_template_formatter)
                            
                            metadata = data.get('metadata', {})
                            crossfile_context = data.get('crossfile_context', {})
                            
                            # Prepare args for formatter
                            formatter_args = {
                                "template": config['template'],
                                "prefix": prefix,
                                "suffix": suffix,
                                "snippets": crossfile_context.get('list', []),
                                "filepath": metadata.get('file', f'unknown.{lang}'),
                                "language": lang
                            }
                            
                            fim_prompt = formatter(**formatter_args)
                            
                            new_record = {
                                "prompt": fim_prompt,
                                "groundtruth": middle
                            }
                            
                            outfile.write(json.dumps(new_record) + '\n')

                        except json.JSONDecodeError:
                            print(f"Warning: JSON decode error on line {i+1} of {input_file}. Skipping.")
                        except KeyError as e:
                            print(f"Warning: Missing key {e} on line {i+1} of {input_file}. Skipping.")

                print(f"  Successfully converted {lang} dataset for {model_name}.")

            except Exception as e:
                print(f"An error occurred while processing {lang} for {model_name}: {e}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.realpath(__file__))
    
    input_files = {
        'python': os.path.join(script_dir, 'crosscodeeval_data', 'python', 'line_completion.jsonl'),
        'java': os.path.join(script_dir, 'crosscodeeval_data', 'java', 'line_completion.jsonl')
    }
    output_base_dir = script_dir
    
    convert_dataset_for_models(input_files, output_base_dir)
