# Python

Author: Sandeep Belgavi. Package `belgavi_llm`, one subpackage per episode (`lNN_<topic>`).

```
pip install -e "python[l01]"          # Episode 1: tokens
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e "python[l02]"          # Episode 2: transformer (plus CPU PyTorch above)
pip install -e "python[dev,l01,l02]"  # plus tests and lint
python -m belgavi_llm.l03_data.demo --out data/cache/l03   # Episode 3: data (standard library only)
pip install -e "python[l04]"          # Episode 4: LoRA on the CPU (plus CPU PyTorch above)
pip install -e "python[l04,l04-gpu]"  # Episode 4: QLoRA on an NVIDIA GPU (CUDA PyTorch)
python -m belgavi_llm.hardware        # hardware report
```
