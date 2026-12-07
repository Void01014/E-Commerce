# E-Commerce Support AI

Chatbot intelligent pour le service client e-commerce basé sur **Qwen2.5-1.5B-Instruct**, fine-tuné avec **LoRA** et **QLoRA** sur le dataset **Bitext Customer Support LLM Chatbot Training Dataset**, évalué avec BLEU / ROUGE / BERTScore et déployé via **vLLM**.

## Architecture du projet

```text
E-Commerce/
├── data/                   # Datasets bruts et prétraités (Train / Val / Test 80/10/10)
├── notebooks/              # Notebooks d'exploration, entraînement et évaluation
├── outputs/                # Adaptateurs LoRA/QLoRA, logs et résultats d'évaluation
├── scripts/                # Scripts utilitaires (ex: vérification environnement, lancement vLLM)
├── src/e_commerce/         # Code source modulaire (preprocessing, training, eval, api)
├── .env.example            # Variables d'environnement
├── pyproject.toml          # Dépendances Python gérées par uv
└── README.md
```

## Démarrage rapide

### 1. Environnement Python (uv + Python 3.11 + CUDA)

```powershell
uv sync
```

Pour activer l'environnement virtuel :

```powershell
.venv\Scripts\activate
```

Ou exécuter directement avec `uv run` :

```powershell
uv run python scripts/check_env.py
```

### 2. Jupyter Notebook

```powershell
uv run jupyter lab
```

Sélectionner le kernel Python du `.venv` (`e-commerce`).

### 3. Étape 5 — Déploiement vLLM (Docker / WSL2)

> **Note Windows :** `vllm` nécessite Linux (CUDA). Sur Windows, utilisez **Docker Desktop (WSL2 + NVIDIA Container Toolkit)** ou **WSL2 Ubuntu**.

Exemple avec Docker :

```bash
docker run --gpus all -p 8000:8000 \
  -v ./outputs/merged_model:/model \
  vllm/vllm-openai:latest \
  --model /model --dtype float16 --max-model-len 2048
```
