# Vast.ai Beginner Guide — E-Commerce Support AI

Follow these steps to rent a fast cloud GPU on **Vast.ai**, run **LoRA**, **QLoRA**, **Evaluation**, and **vLLM**, and bring your results back to your PC.

---

## Step 1: Rent an Instance on Vast.ai
1. Create an account at [vast.ai](https://vast.ai) and add **$5–$10** credit (this project will cost **<$1** total).
2. Go to **Templates** $\rightarrow$ select **`PyTorch (CUDA 12.x)`** (or `vastai/pytorch`).
3. Go to **Search** and filter:
   - **GPU:** **RTX 4090 (24 GB)** or **RTX 3090 (24 GB)** (usually ~$0.25–$0.40/hr)
   - **Disk Space:** at least **50 GB**
   - **Upload/Download speed:** > 200 Mbps (for fast Hugging Face downloads)
   - **Reliability:** > 98%
4. Click **Rent**, then open **Instances** $\rightarrow$ wait until it says **Open / SSH** $\rightarrow$ click **Open** (Jupyter/Terminal) or copy the **SSH command**.

---

## Step 2: Upload / Clone Your Project
Inside the Vast.ai terminal:

**Option A — If you pushed this repo to GitHub:**
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd E-Commerce
```

**Option B — Or upload from your Windows PowerShell (without GitHub):**
Run this on your **Windows PC** (replace `PORT` and `HOST` with the SSH details from Vast.ai):
```powershell
scp -P <PORT> -r "c:\Users\ycode\Desktop\Youcode\sprint 4\E-Commerce" root@<HOST>:/workspace/E-Commerce
```
*(Skip `.venv` when copying if you want it faster—`vastai_setup.sh` rebuilds `.venv` for Linux automatically.)*

---

## Step 3: Run Setup on Vast.ai
```bash
cd /workspace/E-Commerce
bash scripts/vastai_setup.sh
```
This installs `uv`, all Python packages, `vllm`, verifies CUDA, and builds `data/processed/` if needed.

---

## Step 4: Run Training & Evaluation
Run these in order (or inside `tmux` so they keep running if your browser disconnects):

```bash
# 1. LoRA Fine-Tuning (Étape 3) — ~15-25 min on RTX 4090
uv run python -m e_commerce.train_sft --mode lora --batch-size 8 --grad-accum 2

# 2. QLoRA Fine-Tuning (Étape 4) — ~15-30 min on RTX 4090
uv run python -m e_commerce.train_sft --mode qlora --batch-size 8 --grad-accum 2

# 3. Comparative Evaluation (Base vs. LoRA vs. QLoRA)
uv run python -m e_commerce.evaluate_models --num-samples 200 --batch-size 32
```
*(Tip: Use `--num-samples 0` if you want to evaluate all 2,688 test examples instead of 200.)*

---

## Step 5: Merge Winner & Test vLLM (Étape 5)
Pick whichever model scored best (e.g. `outputs/lora/adapter` or `outputs/qlora/adapter`):

```bash
# 1. Merge adapter into standalone model
uv run python -m e_commerce.merge_and_serve --adapter-dir outputs/lora/adapter

# 2. Start vLLM server (in background or second terminal)
bash scripts/start_vllm.sh outputs/merged_model 8000
```
In a second terminal, test the live vLLM API:
```bash
uv run python -m e_commerce.client_vllm
# Or start the FastAPI wrapper on port 8080:
uv run uvicorn e_commerce.client_vllm:app --host 0.0.0.0 --port 8080
```

---

## Step 6: Download Results & DESTROY Instance!
Before closing Vast.ai, copy `outputs/` back to your Windows PC (from **Windows PowerShell**):
```powershell
scp -P <PORT> -r root@<HOST>:/workspace/E-Commerce/outputs "c:\Users\ycode\Desktop\Youcode\sprint 4\E-Commerce\"
```
Then go to Vast.ai **Instances** $\rightarrow$ click **Destroy** (trash icon) so you stop paying immediately!
