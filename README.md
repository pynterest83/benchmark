# Code Model Benchmark

This directory contains datasets and scripts to benchmark various code completion models using data from the CrossCodeEval benchmark.

## Directory Structure

- `crosscodeeval_data/`: Contains the original line completion datasets for Python and Java.
- `convert.py`: A Python script to preprocess the raw data into the specific Fill-in-the-Middle (FIM) format required by different models.
- `<ModelName>/`: Each model has its own directory which contains:
  - `config.json`: The FIM template and stop tokens for the model.
  - `python.jsonl` / `java.jsonl`: The formatted benchmark datasets. Each line contains a `prompt` to be sent to the model and the `groundtruth` completion.

## How to Use

### 1. Run the Benchmark (Exact Match-EM and Edit Similarity-ES)

For each model you want to test:
1.  Load the corresponding model.
2.  Read the `prompt` from each line of the language file (e.g., `CodeLlama/python.jsonl`).
3.  Use the `stop_tokens` from the `config.json` in the same directory.
4.  Generate the completion for each prompt.

### 2. Evaluate the Results

Compare the model's generated output with the `groundtruth` value from the corresponding line in the `.jsonl` file to evaluate its performance.