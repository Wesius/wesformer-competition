# wesformer

This repo trains a tiny character-level transformer on Tiny Shakespeare.  
The goal is to build the smallest model possible that reaches **2.8 validation bpb**.  
`bpb` means bits per byte on validation text, so lower is better.  
At startup the repo also prints an inference-memory breakdown, where the main score is how many **megabytes are loaded from memory to generate a single token**, and lower is better there too.  
The point is not just to get good validation quality, but to get good validation quality with as little per-token memory traffic as possible.  
Set up the project with `uv sync`.  
Train with `uv run python train.py`.  
The public training text lives in `data/public.txt`, and the character tokenizer is created automatically if it does not already exist.  
At the end of every epoch, training prints validation `bpb` and a sample generation.  
If you want to change the model, start with `config.yaml`, `transformer.py`, and `train.py`.
