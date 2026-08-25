```
hf download Qwen/Qwen2.5-7B-Instruct-FP8
python -m mlx_lm.convert --hf-path ./model --mlx-path ./model-mlx
mlx_lm.server --model <fullpath/model-mlx> --port 8000
```