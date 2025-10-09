# used for measuring gpu peak memory

cd evaluation/LongBench

# model="Meta-Llama-3.1-8B-Instruct"
model="longchat-v1.5-7b-32k"

for prefill_length in 32000 ; do
  CUDA_VISIBLE_DEVICES=1 \
  python pred_gpucpu_sink_local_peakgpu.py \
    --model "$model" \
    --method "full" \
    --bsz 15 \
    --prefill_length "$prefill_length" \
    --decode_length 100 \
    --kvcache_storein "cpu" \

done