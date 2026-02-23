/**
 * Data Preprocessing Utilities
 *
 * Covers the critical preprocessing stage of any ML pipeline:
 *   1. Feature Normalization (min-max scaling)
 *   2. One-Hot Encoding for labels
 *   3. Stratified Train/Test Split
 *   4. Tensor Conversion
 */

import * as tf from '@tensorflow/tfjs';
import { IrisSample, IrisFeatures, IrisLabel, NUM_CLASSES, extractFeatures, extractLabels } from './irisDataset';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface NormalizationParams {
    min: number[];
    max: number[];
}

export interface SplitResult {
    trainSamples: IrisSample[];
    testSamples: IrisSample[];
}

export interface TensorData {
    features: tf.Tensor2D;
    labels: tf.Tensor2D;
}

export interface PreparedData {
    train: TensorData;
    test: TensorData;
    normParams: NormalizationParams;
}

// ---------------------------------------------------------------------------
// Normalization (Min-Max Scaling)
// ---------------------------------------------------------------------------

/**
 * Computes the min and max of each feature column.
 *
 * WHY: Neural networks converge faster when inputs are on a similar scale.
 * Min-max scaling maps each feature to [0, 1].
 */
export function computeNormParams(features: IrisFeatures[]): NormalizationParams {
    const numFeatures = features[0].length;
    const min = new Array<number>(numFeatures).fill(Infinity);
    const max = new Array<number>(numFeatures).fill(-Infinity);

    for (const row of features) {
        for (let j = 0; j < numFeatures; j++) {
            if (row[j] < min[j]) min[j] = row[j];
            if (row[j] > max[j]) max[j] = row[j];
        }
    }

    return { min, max };
}

/**
 * Applies min-max normalization: value' = (value - min) / (max - min).
 */
export function normalizeFeatures(
    features: IrisFeatures[],
    params: NormalizationParams,
): number[][] {
    return features.map((row) =>
        row.map((val, j) => {
            const range = params.max[j] - params.min[j];
            return range === 0 ? 0 : (val - params.min[j]) / range;
        }),
    );
}

// ---------------------------------------------------------------------------
// One-Hot Encoding
// ---------------------------------------------------------------------------

/**
 * Converts an integer label to a one-hot vector.
 *
 * Example: label 1 with 3 classes → [0, 1, 0]
 *
 * WHY: Softmax output returns probabilities for each class.
 * One-hot encoding lets us measure the loss as categorical cross-entropy.
 */
export function oneHotEncode(labels: IrisLabel[], numClasses: number = NUM_CLASSES): number[][] {
    return labels.map((label) => {
        const vec = new Array<number>(numClasses).fill(0);
        vec[label] = 1;
        return vec;
    });
}

// ---------------------------------------------------------------------------
// Stratified Train/Test Split
// ---------------------------------------------------------------------------

/**
 * Splits data into train and test sets while preserving class proportions.
 *
 * WHY: A naive random split could accidentally put most of one class into
 * the test set, giving misleading accuracy. Stratification prevents this.
 *
 * @param samples  Full dataset
 * @param testRatio  Fraction of data for testing (default 0.2 = 20%)
 * @param seed  Optional seed for reproducibility
 */
export function stratifiedSplit(
    samples: IrisSample[],
    testRatio: number = 0.2,
    seed?: number,
): SplitResult {
    // Group samples by label
    const groups = new Map<IrisLabel, IrisSample[]>();
    for (const sample of samples) {
        const group = groups.get(sample.label) ?? [];
        group.push(sample);
        groups.set(sample.label, group);
    }

    const trainSamples: IrisSample[] = [];
    const testSamples: IrisSample[] = [];

    // Simple seeded random for reproducibility
    let rng = seed !== undefined ? seededRandom(seed) : Math.random;

    for (const [, group] of groups) {
        // Shuffle within each class
        const shuffled = [...group].sort(() => rng() - 0.5);
        const splitIdx = Math.max(1, Math.round(shuffled.length * (1 - testRatio)));
        trainSamples.push(...shuffled.slice(0, splitIdx));
        testSamples.push(...shuffled.slice(splitIdx));
    }

    return { trainSamples, testSamples };
}

/** Simple seeded PRNG (mulberry32). */
function seededRandom(seed: number): () => number {
    return () => {
        seed |= 0;
        seed = (seed + 0x6d2b79f5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

// ---------------------------------------------------------------------------
// Tensor Conversion
// ---------------------------------------------------------------------------

/**
 * Converts arrays to TensorFlow tensors for model consumption.
 */
export function toTensors(features: number[][], labels: number[][]): TensorData {
    return {
        features: tf.tensor2d(features),
        labels: tf.tensor2d(labels),
    };
}

// ---------------------------------------------------------------------------
// Full Preparation Pipeline
// ---------------------------------------------------------------------------

/**
 * Runs the complete preprocessing pipeline:
 *   1. Split into train/test (stratified)
 *   2. Normalize features (fit on train, apply to both)
 *   3. One-hot encode labels
 *   4. Convert to tensors
 */
export function prepareData(samples: IrisSample[], testRatio = 0.2, seed = 42): PreparedData {
    // Step 1: Stratified split
    const { trainSamples, testSamples } = stratifiedSplit(samples, testRatio, seed);

    // Step 2: Extract features & labels
    const trainFeatures = extractFeatures(trainSamples);
    const testFeatures = extractFeatures(testSamples);
    const trainLabels = extractLabels(trainSamples);
    const testLabels = extractLabels(testSamples);

    // Step 3: Normalize (fit on TRAINING data only — prevents data leakage!)
    const normParams = computeNormParams(trainFeatures);
    const trainNorm = normalizeFeatures(trainFeatures, normParams);
    const testNorm = normalizeFeatures(testFeatures, normParams);

    // Step 4: One-hot encode
    const trainOneHot = oneHotEncode(trainLabels);
    const testOneHot = oneHotEncode(testLabels);

    // Step 5: Convert to tensors
    return {
        train: toTensors(trainNorm, trainOneHot),
        test: toTensors(testNorm, testOneHot),
        normParams,
    };
}
