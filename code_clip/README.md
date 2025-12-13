# Extrator de embeddings (CLIP)

Script para extrair embeddings de todas as imagens em um diretório usando o modelo CLIP via `transformers`.

Uso rápido:

```bash
python extract_embeddings.py --data_dir /home/leonardocampos/leonardocampos/projetoFurtado/dataset/org --output resultados/embeddings.npz
```

Requisitos:
- `transformers`, `torch`, `numpy`, `Pillow`, `tqdm` (veja `requirements.txt`).

Saída:
- Um arquivo `.npz` contendo `embeddings` (array float32 NxD) e `paths` (array de strings).

Notas:
- O script detecta GPU automaticamente se disponível.
- Para grandes datasets, ajuste `--batch_size`.