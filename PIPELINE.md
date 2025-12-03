# Pipeline de Execução - GAN HandPD

## 🔄 Fluxo Completo do Experimento

### Fase 1: Preparação e Configuração
```
1. Instalação de dependências
   └─> pip install -r requirements.txt

2. Verificação do dataset
   └─> 600 imagens HandPD em dataset/ds-HandPD/handPD/
```

### Fase 2: Treinamento da GAN
```
1. Carregar dataset HandPD
   └─> 600 imagens RGB (128x128)
   
2. Inicializar modelos
   ├─> Generator: latent_dim=100 → RGB 128x128
   └─> Discriminator: RGB 128x128 → [0,1]
   
3. Treinar por 200 épocas
   ├─> Salvar checkpoints a cada 25 épocas
   ├─> Salvar amostras a cada 10 épocas
   └─> Monitorar perdas G_loss e D_loss
```

### Fase 3: Geração por Porcentagem
```
Para cada porcentagem P de 5% a 100% (incremento 5%):
   
   1. Calcular N = 600 × (P/100)
   
   2. Gerar N imagens sintéticas
      └─> Salvar em ./generated_images/by_percentage/P_percent/
   
   3. Criar preview em grade (5×5)
      └─> Salvar grid_preview.png

Resultado: 20 diretórios com imagens geradas
```

### Fase 4: Avaliação com FID
```
Para cada porcentagem:
   
   1. Calcular FID Score
      ├─> Comparar: dataset real vs imagens geradas
      └─> Usar Inception v3 features (dims=2048)
   
   2. Salvar score no dicionário
   
3. Gerar gráfico FID vs Porcentagem
   └─> fid_scores_by_percentage.png
```

### Fase 5: Análise e Relatórios
```
1. Criar DataFrame com resultados
   ├─> Porcentagem
   ├─> Imagens geradas
   ├─> Total de imagens
   └─> FID Score
   
2. Salvar CSV
   └─> augmentation_results.csv
   
3. Gerar visualizações
   ├─> Gráfico de barras (imagens por %)
   ├─> Gráfico de linha (total acumulado)
   └─> Comparação visual de amostras
```

## 📊 Estrutura de Saída

```
generated_images/
├── by_percentage/
│   ├── 005_percent/          # 30 imagens (5% de 600)
│   │   ├── generated_00000.png
│   │   ├── generated_00001.png
│   │   ├── ...
│   │   └── grid_preview.png
│   ├── 010_percent/          # 60 imagens (10% de 600)
│   ├── 015_percent/          # 90 imagens
│   ├── ...
│   └── 100_percent/          # 600 imagens (100% de 600)
│
├── fid_scores_by_percentage.png
├── augmentation_statistics.png
├── percentage_comparison.png
├── training_losses.png
├── generated_samples.png
└── augmentation_results.csv
```

## 📈 Tabela de Geração

| Porcentagem | Imagens Reais | Imagens Geradas | Total | Fator de Aumentação |
|-------------|---------------|-----------------|-------|---------------------|
| 5%          | 600           | 30              | 630   | 5.0%                |
| 10%         | 600           | 60              | 660   | 10.0%               |
| 15%         | 600           | 90              | 690   | 15.0%               |
| 20%         | 600           | 120             | 720   | 20.0%               |
| 25%         | 600           | 150             | 750   | 25.0%               |
| 30%         | 600           | 180             | 780   | 30.0%               |
| 35%         | 600           | 210             | 810   | 35.0%               |
| 40%         | 600           | 240             | 840   | 40.0%               |
| 45%         | 600           | 270             | 870   | 45.0%               |
| 50%         | 600           | 300             | 900   | 50.0%               |
| 55%         | 600           | 330             | 930   | 55.0%               |
| 60%         | 600           | 360             | 960   | 60.0%               |
| 65%         | 600           | 390             | 990   | 65.0%               |
| 70%         | 600           | 420             | 1020  | 70.0%               |
| 75%         | 600           | 450             | 1050  | 75.0%               |
| 80%         | 600           | 480             | 1080  | 80.0%               |
| 85%         | 600           | 510             | 1110  | 85.0%               |
| 90%         | 600           | 540             | 1140  | 90.0%               |
| 95%         | 600           | 570             | 1170  | 95.0%               |
| 100%        | 600           | 600             | 1200  | 100.0%              |

**Total de imagens sintéticas geradas: 6.300**

## ⏱️ Tempo Estimado de Execução

- **Treinamento (200 épocas)**: ~2-4 horas (GPU) / ~12-24 horas (CPU)
- **Geração por porcentagem**: ~30-60 minutos
- **Cálculo de FID (20 cenários)**: ~20-40 minutos
- **Total**: ~3-6 horas (GPU) / ~14-28 horas (CPU)

## 🎯 Checklist de Execução

- [ ] Dependências instaladas (`requirements.txt`)
- [ ] Dataset HandPD disponível (600 imagens)
- [ ] Executar célula de imports
- [ ] Executar célula de definição da GAN
- [ ] Executar célula de carregamento do dataset
- [ ] Treinar a GAN (200 épocas)
- [ ] Gerar imagens por porcentagem (5% a 100%)
- [ ] Calcular FID Scores
- [ ] Gerar relatórios e visualizações
- [ ] Verificar arquivos de saída

## 🔍 Análise dos Resultados

### Perguntas a serem respondidas:

1. **Qual a qualidade inicial?** → Verificar FID em 5%
2. **Quando a qualidade estabiliza?** → Analisar curva de FID
3. **Existe limiar ótimo?** → Identificar ponto de inflexão
4. **100% é sempre melhor?** → Comparar FID em diferentes porcentagens
5. **Overfitting em alta porcentagem?** → Verificar se FID piora

### Métricas de Sucesso:

- ✅ FID Score < 50: Qualidade aceitável
- ✅ FID Score < 30: Boa qualidade
- ✅ FID Score < 20: Excelente qualidade
- ✅ Curva de perda convergindo
- ✅ Imagens visualmente plausíveis

---

**Objetivo Final:** Determinar o limiar ótimo de aumentação de dados onde a qualidade das imagens geradas maximiza o benefício para o dataset sem introduzir ruído excessivo.
