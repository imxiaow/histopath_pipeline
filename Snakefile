configfile: "config.yaml"

IMAGE_SIZE = config["image_size"]
SEED = config["seed"]

rule all:
    input:
        "results/evaluation_report.json"

# ---- Stage 0: synthetic data (stand-in for real Providence/TCGA slide tiles) ----
rule generate_train:
    output:
        directory("data/raw/train")
    shell:
        "python3 scripts/generate_synthetic_data.py --out {output} "
        "--n {config[n_train]} --size {IMAGE_SIZE} --seed {SEED}"

rule generate_val:
    output:
        directory("data/raw/val")
    shell:
        "python3 scripts/generate_synthetic_data.py --out {output} "
        "--n {config[n_val]} --size {IMAGE_SIZE} --seed {SEED}1"

rule generate_test:
    output:
        directory("data/raw/test")
    shell:
        "python3 scripts/generate_synthetic_data.py --out {output} "
        "--n {config[n_test]} --size {IMAGE_SIZE} --seed {SEED}2"

# ---- Stage 1: preprocessing (OpenCV resize/normalize) ----
rule preprocess:
    input:
        "data/raw/{split}"
    output:
        "data/processed/{split}.npz"
    shell:
        "python3 scripts/preprocess.py --raw-dir {input} --out {output} --image-size {IMAGE_SIZE}"

# ---- Stage 2: transfer learning ----
rule train:
    input:
        train="data/processed/train.npz",
        val="data/processed/val.npz"
    output:
        model="results/model.keras",
        history="results/history.json"
    shell:
        "python3 scripts/train_transfer_learning.py "
        "--train {input.train} --val {input.val} "
        "--backbone {config[backbone]} --weights {config[pretrained_weights]} "
        "--image-size {IMAGE_SIZE} --epochs {config[epochs]} --batch-size {config[batch_size]} "
        "--model-out {output.model} --history-out {output.history}"

# ---- Stage 3: evaluation ----
rule evaluate:
    input:
        model="results/model.keras",
        test="data/processed/test.npz"
    output:
        "results/evaluation_report.json"
    shell:
        "python3 scripts/evaluate.py --model {input.model} --test {input.test} --out {output}"
