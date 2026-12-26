"""Build a tiny random GPT-2 with a BPE tokenizer trained on PyPI summaries, for smoke-testing
scripts/run_real_llm.py without downloading weights.  Usage: python scripts/make_smoke_model.py <data dir> <out dir>"""
import json, os, sys
ddir, out = sys.argv[1], sys.argv[2]
from tokenizers import ByteLevelBPETokenizer
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
meta=[json.loads(l) for l in open(os.path.join(ddir, 'pypi_meta.jsonl'))]
corpus=[f"{m.get('summary','')}\n$ pip install {m['name']}\nimport {m['name']}\n" for m in meta if not m.get('missing')]
bpe=ByteLevelBPETokenizer(); bpe.train_from_iterator(corpus, vocab_size=1500, min_frequency=1, special_tokens=["<|eos|>"])
tok=PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<|eos|>", pad_token="<|eos|>")
m=GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_layer=2, n_embd=64, n_head=2, n_positions=2048, eos_token_id=0, bos_token_id=0))
m.save_pretrained(out); tok.save_pretrained(out)
print('saved', out)
