# measure accuracy, support personal define kv usage rate, dataset and method 

cd evaluation/LongBench

# model="Meta-Llama-3.1-8B-Instruct"
# model="longchat-v1.5-7b-32k"
model="Mistral-7B-Instruct-v0.2"

# CUDA_VISIBLE_DEVICES=1 python pred_gpucpu_shortinputids_sink_local.py --model $model --task "multi_news" --chunk_size 14 --method "semantic" --token_budget_rate 0.075 | tee sin_local.log
# CUDA_VISIBLE_DEVICES=1 python -u eval.py --model $model

# exit 0

for task in "hotpotqa" "2wikimqa" "gov_report" "multi_news" "triviaqa" "narrativeqa" "qasper" 
do

    for token_budget_rate in 0.1
    do
        CUDA_VISIBLE_DEVICES=1 python pred_gpucpu_shortinputids_sink_local.py --model $model --task $task --chunk_size 14 --method "semantic" --token_budget_rate $token_budget_rate | tee sin_local.log
        CUDA_VISIBLE_DEVICES=1 python -u eval.py --model $model
    done
done