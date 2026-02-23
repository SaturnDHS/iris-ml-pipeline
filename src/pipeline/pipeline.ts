/**
 * ML Pipeline Orchestrator
 *
 * This is the heart of the project — it ties together every stage of the
 * ML pipeline into a single, reproducible workflow:
 *
 *   1. Load data
 *   2. Preprocess (normalize, encode, split)
 *   3. Build model
 *   4. Train
 *   5. Evaluate & report metrics
 *   6. Demo predictions
 */

import * as tf from '@tensorflow/tfjs';
import {
    loadIrisDataset,
    CLASS_NAMES,
    IrisFeatures,
} from '../data/irisDataset';
import { prepareData } from '../data/preprocessing';
import {
    createModel,
    trainModel,
    evaluateModel,
    predict,
    predictProbabilities,
    TrainConfig,
} from '../model/irisModel';
import { generateReport, formatReport } from '../utils/metrics';
import { Logger } from '../utils/logger';

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

const logger = new Logger('Pipeline');

export interface PipelineConfig {
    testRatio: number;
    seed: number;
    trainConfig: Partial<TrainConfig>;
}

const DEFAULT_PIPELINE_CONFIG: PipelineConfig = {
    testRatio: 0.2,
    seed: 42,
    trainConfig: {
        epochs: 100,
        batchSize: 16,
        validationSplit: 0.15,
        learningRate: 0.01,
        verbose: 0,
    },
};

/**
 * Runs the complete ML pipeline end-to-end.
 */
export async function runPipeline(
    config: Partial<PipelineConfig> = {},
): Promise<void> {
    const cfg = { ...DEFAULT_PIPELINE_CONFIG, ...config };

    console.log('');
    console.log('🌸 Iris ML Pipeline — TensorFlow.js + TypeScript');
    console.log('━'.repeat(50));
    console.log('');

    // ─── Step 1: Load Data ───
    logger.info('Loading Iris dataset...');
    const samples = loadIrisDataset();
    logger.info(`Loaded ${samples.length} samples`);

    // ─── Step 2: Preprocess ───
    logger.info('Preprocessing data...');
    const { train, test, normParams } = prepareData(samples, cfg.testRatio, cfg.seed);
    const trainSize = train.features.shape[0];
    const testSize = test.features.shape[0];
    logger.info(`Train: ${trainSize} samples | Test: ${testSize} samples`);

    // ─── Step 3: Build Model ───
    logger.info('Building model...');
    const model = createModel(cfg.trainConfig.learningRate);
    model.summary();

    // ─── Step 4: Train ───
    logger.info(`Training for ${cfg.trainConfig.epochs ?? 100} epochs...`);
    console.log('');
    const { history } = await trainModel(model, train, cfg.trainConfig);

    const finalAcc = history.history['acc']?.slice(-1)[0];
    const finalLoss = history.history['loss']?.slice(-1)[0];
    console.log('');
    logger.info(`Training complete — final acc: ${Number(finalAcc).toFixed(4)}, loss: ${Number(finalLoss).toFixed(4)}`);

    // ─── Step 5: Evaluate on Test Set ───
    logger.info('Evaluating on test set...');
    const { loss, accuracy } = evaluateModel(model, test);
    logger.info(`Test loss: ${loss.toFixed(4)} | Test accuracy: ${(accuracy * 100).toFixed(1)}%`);

    // Get predictions for detailed metrics
    const predictions = model.predict(test.features) as tf.Tensor;
    const predClasses = Array.from(predictions.argMax(-1).dataSync()) as number[];
    const actualClasses = Array.from(test.labels.argMax(-1).dataSync()) as number[];

    const report = generateReport(predClasses, actualClasses);
    console.log(formatReport(report));

    // ─── Step 6: Demo Predictions ───
    console.log('');
    console.log('🔮 Demo Predictions');
    console.log('─'.repeat(50));

    const demoSamples: { name: string; features: IrisFeatures }[] = [
        { name: 'Typical Setosa', features: [5.0, 3.4, 1.5, 0.2] },
        { name: 'Typical Versicolor', features: [5.9, 2.8, 4.5, 1.3] },
        { name: 'Typical Virginica', features: [6.7, 3.1, 5.6, 2.4] },
        { name: 'Ambiguous sample', features: [6.0, 2.7, 5.1, 1.6] },
    ];

    for (const demo of demoSamples) {
        const classIdx = predict(model, demo.features, normParams);
        const probs = predictProbabilities(model, demo.features, normParams);
        const probStr = probs.map((p, i) => `${CLASS_NAMES[i]}: ${(p * 100).toFixed(1)}%`).join(' | ');
        console.log(`  ${demo.name}: ${CLASS_NAMES[classIdx]} → [${probStr}]`);
    }

    console.log('');
    console.log('━'.repeat(50));
    console.log('✅ Pipeline complete!');
    console.log('');

    // Clean up tensors
    predictions.dispose();
    train.features.dispose();
    train.labels.dispose();
    test.features.dispose();
    test.labels.dispose();
}
