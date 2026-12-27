#!/usr/bin/env bash
set -euo pipefail

REPO="/home/usuario/proyectos/soliton-transmute"
PY="/home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python"
cd "$REPO"

echo '@@TP pasos=limpiar_disco,smoke,transmutar_64L,empaquetar_bacodi,validar_codi'

# ------------------------------------------------------------------
# Step 1: Safe Disk Cleanup (25 GB -> ~48 GB Free)
# ------------------------------------------------------------------
FREE_BEFORE=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
echo "@@TP fase=limpiar_disco tope=120 detalle=\"Limpiando artefactos v1 12GB + PoCs /tmp (antes: ${FREE_BEFORE}G libres)\""
TARGETS=(
  "/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv.bacodi"
  "/home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv"
  "/tmp/w6_audit"
  "/tmp/w6_kernel_loop"
  "/tmp/w7_qoq"
  "/tmp/w8_qtip_ptx_poc"
  "/tmp/w8_qtip_viterbi_poc"
  "/tmp/w9_imma_s4_poc"
)
TOTAL=${#TARGETS[@]}
for i in "${!TARGETS[@]}"; do
  rm -rf "${TARGETS[$i]}"
  DONE=$((i + 1))
  echo "@@TP hecho=${DONE} total=${TOTAL} unidad=items detalle=\"Eliminado $(basename "${TARGETS[$i]}")\""
done
FREE_AFTER=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
echo "[limpiar_disco] free_before=${FREE_BEFORE}G free_after=${FREE_AFTER}G"
if [ "$FREE_AFTER" -lt 45 ]; then
  echo "@@TP resultado=\"MAL limpiar_disco: solo ${FREE_AFTER}G libres (< 45G)\""
  exit 1
fi
echo "@@TP resultado=\"ok limpiar_disco: ${FREE_BEFORE}G -> ${FREE_AFTER}G libres\""

# ------------------------------------------------------------------
# Step 2: Mandatory Smoke Test on GPU 0 BEFORE Full Run
# ------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=0 flock /tmp/gpu0_soliton.lock \
  "$PY" "$REPO/scripts/exportar_27b_12gb_superkv.py" \
    --smoke-test \
    --o-proj-w3 \
    --prepack-imma \
    --cleanup-resume

# ------------------------------------------------------------------
# Step 3: Full 64-Layer 27B v3 Transmutation + .bacodi Pack on GPU 0
# ------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=0 flock /tmp/gpu0_soliton.lock \
  "$PY" "$REPO/scripts/exportar_27b_12gb_superkv.py" \
    --gpu 0 \
    --model-dir /home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16 \
    --out-dir /home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v3 \
    --bacodi-out /home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v3.bacodi \
    --eval-out /home/usuario/proyectos/soliton-transmute/outputs/eval_27b_12gb_superkv_v3.json \
    --calib-seqs 64 \
    --calib-seq-len 2048 \
    --mla-c-kv-dim 512 \
    --o-proj-w3 \
    --prepack-imma \
    --cleanup-resume \
    --skip-codi-vram-probe

ln -sf qwen3.8-27b-soliton-12gb-superkv-v2.bacodi.dflash2 \
  /home/usuario/Proyectos/models-cache/qwen3.8-27b-soliton-12gb-superkv-v3.bacodi.dflash2

# ------------------------------------------------------------------
# Step 4: End-to-End codi-engine (1c4422b) Validation on GPU 1
# ------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=1 CODI_LOW_VRAM=1 flock /tmp/gpu1_soliton.lock \
  "$PY" "$REPO/scripts/validar_codi_27b_v3.py"
