Test data for pym-gguf. Everything here is small. Nothing secret. Made with the scripts in ../tools.

real/shardN.head.gguf, engram.head.gguf, shard1.head.gguf
    Header-only copies (metadata + tensor directory) of the real model files, from the public a public DeepSeek-V4.1-Flash GGUF checkpoint
    (3.58bpw-Q2_K, shards 1,2,4..8) and unsloth/DeepSeek-V4.1-Flash-1017-GGUF (engram IQ4_NL). Shard 1 holds only metadata and the tokenizer (5.8 MB).
    Shard 3 (the 135 GB Engram table of the AtomicChat build) is replaced by the Unsloth Engram file in our deployment.
samples/*.bin, *.f32
    8 blocks (64 values for float types) cut from real tensors at their true file offsets, and the float values the python `gguf` package decodes from them.
golden/*.bin, *.f32
    Random blocks with sane scales for every supported type and the python oracle's decoded values.
golden_tok/tokenizer_golden.json
    Texts and the token ids from the HF tokenizers library running DeepSeek's tokenizer.json.
template_golden.json
    Message lists, options and the prompt strings produced by DeepSeek's official encoding.py, plus completion-parsing cases.
