#!/usr/bin/env bash
# Run from the repository root on Apple Silicon. Stores all dependencies in build/.
set -euo pipefail
root=build/specialists
mkdir -p "$root"
checkout() {
    if [[ ! -d "$root/$1/.git" ]]; then
        git init -q "$root/$1"
        git -C "$root/$1" fetch -q --depth 1 "$2" "$3"
        git -C "$root/$1" checkout -q --detach FETCH_HEAD
    fi
    test "$(git -C "$root/$1" rev-parse HEAD)" = "$3"
}
download() {
    if [[ ! -f "$2" ]]; then
        curl -fLsS --retry 3 "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
checkout drs https://github.com/wangchunliu/DRS-pretrained-LMM bbd0b3d61a5a11a490268f6c091aa98db7553ceb
checkout amr https://github.com/goodbai-nlp/AMRBART 37e5742411e74d4269c33e8f2c5f5a8a0ed51241
checkout ud-boxer https://github.com/WPoelman/ud-boxer cc0bfbf299aabc433fb44023cbafb809bd12b792
checkout fairseq https://github.com/facebookresearch/fairseq 83e615d66905b8ca7483122a37da1a85f13f4b8e
for arm in drs amr; do
    if [[ "$arm" = drs ]]; then
        repo=laihuiyuan/DRS-LMM
        rev=04d186b8863dbc4d2ef4e35cca4d011fb43d9f8d
        files=(sentencepiece.bpe.model)
    else
        repo=xfbai/AMRBART-large-finetuned-AMR3.0-AMRParsing-v2
        rev=12f7e78e3dfa6f37ddbbf77c4c152b4fc39bc512
        files=(merges.txt vocab.json)
    fi
    mkdir -p "$root/$arm-model"
    for file in config.json pytorch_model.bin special_tokens_map.json tokenizer_config.json "${files[@]}"; do
        download "https://huggingface.co/$repo/resolve/$rev/$file" "$root/$arm-model/$file"
    done
done
[[ -d "$root/env" ]] || uv venv --python 3.10 "$root/env"
uv pip install --python "$root/env/bin/python" torch==2.6.0 transformers==4.30.2 'numpy<2' sentencepiece penman networkx
download 'https://github.com/transition-amr-parsing/parser-model-hub/raw/97e592a55e5d8c1c2faaea0ff2ef47d512c8f145/models/both_doc+sen_trainsliding_ws400x100-seed42.zip' "$root/doc.zip"
unzip -qo "$root/doc.zip" -d "$root/ibm-model"
for model in bart.base bart.large; do
    if [[ ! -s "$root/$model/dict.txt" || ! -s "$root/$model/model.pt" ]]; then
        curl -fLsS --retry 3 "https://dl.fbaipublicfiles.com/fairseq/models/$model.tar.gz" | tar -xz -C "$root" "$model/model.pt" "$model/dict.txt"
    fi
done
for file in encoder.json vocab.bpe; do
    download "https://dl.fbaipublicfiles.com/fairseq/gpt2_bpe/$file" "$root/$file"
done
[[ -d "$root/ibm" ]] || uv venv --python 3.8 "$root/ibm"
uv pip install --python "$root/ibm/bin/python" 'pip<24.1' 'setuptools<70' wheel numpy==1.23.5 cython==0.29.37 torch==1.13.1
export CFLAGS=-Wno-invalid-specialization CXXFLAGS=-Wno-invalid-specialization
"$root/ibm/bin/pip" install --no-build-isolation 'lxml<5' "$root/fairseq"
"$root/ibm/bin/pip" install --no-build-isolation transition-neural-parser==0.5.4 pyinstrument==4.7.3 torch-scatter==2.1.2
