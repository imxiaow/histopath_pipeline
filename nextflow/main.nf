#!/usr/bin/env nextflow
/*
 * Nextflow DSL2 equivalent of ../Snakefile.
 *
 * NOTE: this was written but NOT executed in the sandbox this pipeline was
 * built in -- that sandbox's network allowlist blocks get.nextflow.io, so the
 * Nextflow CLI itself couldn't be installed there. The Snakemake version in
 * the parent directory *was* run end-to-end and verified. This file uses the
 * same scripts/ and should run as-is anywhere with a normal internet
 * connection and Java 11+:
 *     curl -s https://get.nextflow.io | bash
 *     ./nextflow run nextflow/main.nf --backbone InceptionResNetV2 --weights imagenet
 *
 * Many bioinformatics-engineer postings ask for Nextflow specifically
 * (pharma/biotech) while others accept Snakemake (more academic) -- having
 * both in one repo covers either screen.
 */
nextflow.enable.dsl=2

params.image_size   = 96
params.n_train       = 160
params.n_val         = 40
params.n_test        = 40
params.seed          = 42
params.backbone      = 'MobileNetV2'
params.weights       = 'none'      // set to 'imagenet' outside a restricted sandbox
params.epochs        = 5
params.batch_size    = 16
params.outdir        = 'results'

process GENERATE_DATA {
    tag "$split"
    input:
        tuple val(split), val(n), val(seedOffset)
    output:
        tuple val(split), path("raw_${split}")
    script:
        """
        python3 ${projectDir}/../scripts/generate_synthetic_data.py \
            --out raw_${split} --n ${n} --size ${params.image_size} \
            --seed ${params.seed + seedOffset}
        """
}

process PREPROCESS {
    tag "$split"
    input:
        tuple val(split), path(raw_dir)
    output:
        tuple val(split), path("${split}.npz")
    script:
        """
        python3 ${projectDir}/../scripts/preprocess.py \
            --raw-dir ${raw_dir} --out ${split}.npz --image-size ${params.image_size}
        """
}

process TRAIN {
    publishDir params.outdir, mode: 'copy'
    input:
        path train_npz
        path val_npz
    output:
        path 'model.keras', emit: model
        path 'history.json'
    script:
        """
        python3 ${projectDir}/../scripts/train_transfer_learning.py \
            --train ${train_npz} --val ${val_npz} \
            --backbone ${params.backbone} --weights ${params.weights} \
            --image-size ${params.image_size} --epochs ${params.epochs} \
            --batch-size ${params.batch_size} \
            --model-out model.keras --history-out history.json
        """
}

process EVALUATE {
    publishDir params.outdir, mode: 'copy'
    input:
        path model
        path test_npz
    output:
        path 'evaluation_report.json'
    script:
        """
        python3 ${projectDir}/../scripts/evaluate.py \
            --model ${model} --test ${test_npz} --out evaluation_report.json
        """
}

workflow {
    splits = Channel.of(
        ['train', params.n_train, 0],
        ['val',   params.n_val,   1],
        ['test',  params.n_test,  2],
    )

    raw = GENERATE_DATA(splits)
    processed = PREPROCESS(raw)

    train_npz = processed.filter { it[0] == 'train' }.map { it[1] }
    val_npz   = processed.filter { it[0] == 'val'   }.map { it[1] }
    test_npz  = processed.filter { it[0] == 'test'  }.map { it[1] }

    trained = TRAIN(train_npz, val_npz)
    EVALUATE(trained.model, test_npz)
}
