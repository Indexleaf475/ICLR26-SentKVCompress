# SentKVComprss

Open source code for the paper "SENTKVCOMPRESS: SENTENCE-LEVEL DYNAMIC KVCACHE COMPRESSION FOR EFFICIENT LONG-CONTEXT LLM INFERENCE"

## Introduction

This project is the open-source implementation of the paper "SENTKVCOMPRESS: SENTENCE-LEVEL DYNAMIC KVCACHE COMPRESSION FOR EFFICIENT LONG-CONTEXT LLM INFERENCE".

In the agent era, large language models (LLMs) handling million-token scale long texts face severe inference efficiency challenges due to terabyte-level KVCache requirements, characterized by high storage overhead and frequent memory access. Existing token-level KVCache compression methods struggle with trade-offs between accuracy and speed in both storage and usage.


1.  **Core Motivation**: Addressing two critical limitations of current approaches: (1) KV storage methods either suffer significant information loss (reducing precision by over 30%) or incur excessive preprocessing overhead with superlinear time growth; (2) KV selection mechanisms either fail to capture semantic relationships (top-10 token recall below 50%) or generate substantial GPU overhead and redundant memory transfers.
2.  **Our Approach**: SentKVCompress introduces a sentence-level dynamic KVCache management framework, leveraging the observation that attention scores aggregate within sentences. It features efficient sentence segmentation and matching compression algorithms (for storage) and optimized sentence selection with KV reuse strategies (for usage).


In this way, SentKVCache can effectively solve above challenge.

## Environment Installation

This project uses Conda for environment management. Please follow the steps below to install the dependencies:

1. Clone this repo (also clone submodules)
```
git clone 
cd SentKVCompress
```
2. Install dependency libraries
```
conda create -yn SentKVCompress python=3.10
conda activate SentKVCompress

# SentKVCompress
pip install -e .

# Flash-Attention
pip install ninja packaging
pip install flash-attn==2.6.3 --no-build-isolation

# Install CMake (with version >= 3.26.4)
conda install cmake

# build libraft
cd kernels/3rdparty/raft
./build.sh libraft
```
3. Compile kernel benchmarks (Optional). Remember to configure env variables for CUDA (Check the [tutorial](https://faculty.cc.gatech.edu/~hyesoon/spr09/installcuda.html)).
```
cd kernels
mkdir build && cd build
cmake ..
make -j
```
4. Build end-to-end operators with PyBind
```
# This will automatically build and link the operators
cd SentKVCompress/ops
bash setup.sh
```
## Evaluation
1. Accuracy
```
cd SentKVCompress/scripts
bash longbench_gpucpu_accuracy_sink_local.sh
```

2. Speed
```
cd SentKVCompress/scripts
bash longbench_gpucpu_sink_local_measurespeed.sh
```

3. Peak Memory
```
cd SentKVCompress/scripts
bash longbench_gpucpu_sink_local_measure_peak_memory.sh
```

4. Ablation
```
cd SentKVCompress/scripts/ablation
bash longbench_gpucpu_shortinputids_sink_local_ablation1.sh
bash longbench_gpucpu_shortinputids_sink_local_ablation2.sh
```

## Citation

If you use this project in your research, please cite our paper.

## License

This open-source project is licensed under the [Apache License 2.0](LICENSE).