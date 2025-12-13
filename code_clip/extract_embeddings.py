#!/usr/bin/env python3
"""Extrator de embeddings de imagens usando CLIP (transformers).

Uso:
  python extract_embeddings.py --data_dir /path/to/images --output embeddings.npz

Gera um arquivo `.npz` com arrays: 'embeddings' (float32, N x D) e 'paths' (N,)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def find_images(directory: Path, recursive: bool = True) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    if recursive:
        files = [p for p in directory.rglob("*") if p.suffix.lower() in exts]
    else:
        files = [p for p in directory.iterdir() if p.suffix.lower() in exts]
    return sorted(files)


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def extract_embeddings(
    paths: List[Path],
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 64,
    device: str | torch.device | None = None,
) -> np.ndarray:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.to(device)
    model.eval()

    embeddings_list: List[np.ndarray] = []

    with torch.no_grad():
        for i in tqdm(range(0, len(paths), batch_size), desc="Batches"):
            batch_paths = paths[i : i + batch_size]
            images = [load_image(p) for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            img_feats = model.get_image_features(pixel_values=pixel_values)
            img_feats = img_feats.detach().cpu().numpy()
            # L2-normalize
            norms = np.linalg.norm(img_feats, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            img_feats = img_feats / norms
            embeddings_list.append(img_feats.astype(np.float32))

    if embeddings_list:
        embeddings = np.concatenate(embeddings_list, axis=0)
    else:
        embeddings = np.zeros((0, model.config.projection_dim), dtype=np.float32)
    return embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrai embeddings de imagens usando CLIP")
    parser.add_argument("--data_dir", type=str, required=True, help="Diretório com imagens")
    parser.add_argument("--output", type=str, default="embeddings.npz", help="Arquivo de saída .npz")
    parser.add_argument("--model", type=str, default="openai/clip-vit-base-patch32", help="Modelo CLIP (transformers)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--no_recursive", action="store_true", help="Não buscar recursivamente")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"Diretório não encontrado: {data_dir}")

    paths = find_images(data_dir, recursive=not args.no_recursive)
    if not paths:
        raise SystemExit(f"Nenhuma imagem encontrada em {data_dir}")

    print(f"Encontradas {len(paths)} imagens. Carregando modelo '{args.model}'...")
    embeddings = extract_embeddings(paths, model_name=args.model, batch_size=args.batch_size)

    out_path = Path(args.output)
    np.savez_compressed(out_path, embeddings=embeddings, paths=np.array([str(p) for p in paths]))
    print(f"Salvo {embeddings.shape[0]} embeddings em '{out_path}' (dim={embeddings.shape[1] if embeddings.size else 0})")


if __name__ == "__main__":
    main()
