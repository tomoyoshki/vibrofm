[private]
default:
    @just -f {{ justfile() }} --list

# Pretrain FOCAL on MOD. Extra flags pass through: just pretrain 0 -batch_size=128
pretrain gpu='0' *flags='':
    python -m vibrofm.train -stage=pretrain -gpu={{ gpu }} {{ flags }}

# Finetune the class head on a set (mod, ict2024, field2026): just finetune ict2024 0 -tag=reference -epochs=10
finetune set='mod' gpu='0' *flags='':
    python -m vibrofm.train -stage=finetune -finetune_set={{ set }} -gpu={{ gpu }} {{ flags }}

# Test the finetuned model; add -tsne=true for a t-SNE plot: just test ict2024 0 -tag=reference
test set='mod' gpu='0' *flags='':
    python -m vibrofm.test -stage=finetune -finetune_set={{ set }} -gpu={{ gpu }} {{ flags }}

# Make .pt windows and index files from a folder of raw Parquet recordings
preprocess raw out:
    python -m vibrofm.data.preprocess -raw={{ raw }} -out={{ out }}

# Preview the docs at http://127.0.0.1:8000 (on a remote server, forward the port: ssh -L 8000:localhost:8000 <server>)
docs port='8000':
    mkdocs serve -a 127.0.0.1:{{ port }}

# Serve the docs to other machines on the network, at http://<this server>:8000
docs-server port='8000':
    mkdocs serve -a 0.0.0.0:{{ port }}
