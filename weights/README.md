# 预训练权重

ESM-2 默认使用 Hugging Face 的 [esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D)，也可以用 `--esm2` 指定本地快照。

ESM-Pep 请从 [ORIDTP 的权重存档](https://doi.org/10.5281/zenodo.15597537) 获取，将包含 `config.json`、`vocab.txt` 和模型参数的目录放在 `weights/esm-pep/`，或用 `--esm-pep` 指定。模型和分词器目录应属于同一快照。已有嵌入缓存时，训练无需再次加载两个预训练模型。

对照评估使用同一存档所发布的 PepAF 权重。将 `fold_1.pt` 至 `fold_5.pt` 放在同一目录，并把该目录传给 `scripts/evaluate.py --published-dir`。
