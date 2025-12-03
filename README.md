# GAN-RMP - Aumentação de Dados com GAN
Trabalho final de Redes Neurais Profundas. 

**GRUPO:** Leo, Edu, Lucas

## 📋 Descrição do Projeto

Este projeto implementa uma **GAN (Generative Adversarial Network)** para aumentação de dados do dataset **HandPD** (imagens de mãos para detecção de Parkinson). O objetivo é analisar o limiar de performance na geração de dados sintéticos em diferentes porcentagens (5% a 100%).

## 🎯 Objetivos

1. Treinar uma GAN com o dataset HandPD (600 imagens)
2. Gerar imagens sintéticas em incrementos de 5% (5%, 10%, 15%, ..., 100%)
3. Avaliar a qualidade das imagens geradas usando **FID Score** (Fréchet Inception Distance)
4. Analisar o impacto da aumentação de dados em diferentes porcentagens

## 📂 Estrutura do Projeto

```
GAN-RMP/
├── code/
│   ├── main.ipynb              # Notebook principal com implementação completa
│   ├── checkpoints/            # Checkpoints do modelo durante treinamento
│   └── generated_images/       # Imagens geradas organizadas
│       ├── by_percentage/      # Imagens por porcentagem (5% a 100%)
│       │   ├── 005_percent/
│       │   ├── 010_percent/
│       │   └── ...
│       ├── fid_scores_by_percentage.png
│       ├── augmentation_statistics.png
│       └── augmentation_results.csv
├── dataset/
│   └── ds-HandPD/
│       └── handPD/             # 600 imagens do dataset original
├── requirements.txt            # Dependências do projeto
└── README.md                   # Este arquivo
```

## 🚀 Como Usar

### 1. Instalação

```bash
# Clone o repositório
cd GAN-RMP

# Instale as dependências
pip install -r requirements.txt
```

### 2. Executar o Notebook

Abra o arquivo `code/main.ipynb` e execute as células na sequência:

1. **Imports e Configurações** - Carrega bibliotecas e configura o ambiente
2. **Definição da GAN** - Define arquitetura do Generator e Discriminator
3. **Carregamento do Dataset** - Carrega as 600 imagens HandPD
4. **Treinamento** - Treina a GAN (200 épocas recomendadas)
5. **Geração por Porcentagem** - Gera imagens de 5% a 100%
6. **Avaliação FID** - Calcula FID Score para cada porcentagem
7. **Análise de Resultados** - Visualiza estatísticas e gráficos

### 3. Estrutura de Geração

Para cada porcentagem (5%, 10%, 15%, ..., 100%):

- **5%**: 30 imagens geradas (5% de 600)
- **10%**: 60 imagens geradas
- **50%**: 300 imagens geradas
- **100%**: 600 imagens geradas

Total: **6.300 imagens sintéticas** geradas em 20 cenários diferentes.

## 🔧 Configurações da GAN

```python
latent_dim = 100           # Dimensão do vetor latente
img_size = 128            # Tamanho das imagens (128x128)
img_channels = 3          # RGB (colorido)
batch_size = 32           
lr = 0.0002              # Learning rate
num_epochs = 200         # Épocas de treinamento
```

## 📊 Métricas de Avaliação

### FID Score (Fréchet Inception Distance)

- Mede a qualidade das imagens geradas
- Quanto **menor** o FID, **melhor** a qualidade
- Compara distribuição de features entre imagens reais e geradas
- Calculado usando a biblioteca `pytorch-fid`

### Análises Disponíveis

1. **Curvas de Perda** - Loss do Generator e Discriminator durante treinamento
2. **FID por Porcentagem** - Gráfico mostrando qualidade em cada porcentagem
3. **Estatísticas de Aumentação** - Número de imagens geradas por cenário
4. **Comparação Visual** - Amostras de imagens em diferentes porcentagens

## 📦 Dependências Principais

- `torch >= 2.0.0` - Framework PyTorch
- `torchvision >= 0.15.0` - Visão computacional
- `pytorch-fid >= 0.3.0` - Cálculo de FID Score
- `numpy >= 1.24.0` - Computação numérica
- `matplotlib >= 3.7.0` - Visualização
- `pandas >= 2.0.0` - Análise de dados
- `tqdm >= 4.65.0` - Barras de progresso

## 📈 Resultados Esperados

Após executar o pipeline completo, você terá:

1. ✅ Modelo GAN treinado com checkpoints salvos
2. ✅ 6.300 imagens sintéticas organizadas por porcentagem
3. ✅ FID Scores para cada porcentagem de aumentação
4. ✅ Gráficos comparativos de qualidade e quantidade
5. ✅ CSV com resultados detalhados (`augmentation_results.csv`)

## 🎓 Aplicação

Este projeto é útil para:

- **Aumentação de dados médicos** (HandPD para Parkinson)
- **Análise de limiar de performance** em GANs
- **Estudo de data augmentation** com deep learning
- **Comparação de métricas** (FID) em diferentes cenários
- **Pesquisa em geração sintética** de imagens médicas

## 👥 Autores

- Leonardo
- Edu  
- Lucas

---

**Disciplina:** Redes Neurais Profundas  
**Dataset:** HandPD (600 imagens de desenhos de espiral e onda)  
**Objetivo:** Análise de Limiar de Performance na Aumentação de Dados via GANs
