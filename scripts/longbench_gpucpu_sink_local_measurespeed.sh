## measure speed, support personal define prefill_len and decode_len

cd evaluation/LongBench

# model="Meta-Llama-3.1-8B-Instruct"
model="longchat-v1.5-7b-32k"

for prefill_length in 128000 ; do
  CUDA_VISIBLE_DEVICES=0 \
  python pred_gpucpu_sink_local_measurespeed_text.py \
    --model "$model" \
    --method "full" \
    --bsz 1 \
    --prefill_length "$prefill_length" \
    --decode_length 100 \
    --kvcache_storein "cpu" \

  sleep 30

  CUDA_VISIBLE_DEVICES=0 \
  python pred_gpucpu_sink_local_measurespeed_text.py \
    --model "$model" \
    --chunk_size 14 \
    --method "semantic" \
    --token_budget_rate 0.1\
    --bsz 1 \
    --prefill_length "$prefill_length" \
    --decode_length 100 \
    --kvcache_storein "cpu"

  sleep 30

  CUDA_VISIBLE_DEVICES=0 \
  python pred_gpucpu_sink_local_measurespeed_text.py \
    --model "$model" \
    --chunk_size 14 \
    --method "semantic" \
    --token_budget_rate 0.1\
    --bsz 1 \
    --prefill_length "$prefill_length" \
    --decode_length 100 \
    --kvcache_storein "cpu" \
    --preload
  
  sleep 30

done