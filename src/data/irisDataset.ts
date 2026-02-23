/**
 * Iris Dataset — Embedded for portability.
 *
 * 150 samples, 4 features (sepal length/width, petal length/width), 3 classes.
 * Source: UCI Machine Learning Repository (Fisher, 1936).
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/** The three species of Iris flower in the dataset. */
export enum IrisLabel {
    Setosa = 0,
    Versicolor = 1,
    Virginica = 2,
}

/** A single observation from the Iris dataset. */
export interface IrisSample {
    /** Sepal length in cm */
    sepalLength: number;
    /** Sepal width in cm */
    sepalWidth: number;
    /** Petal length in cm */
    petalLength: number;
    /** Petal width in cm */
    petalWidth: number;
    /** Species label */
    label: IrisLabel;
}

/** Feature vector (without label). */
export type IrisFeatures = [number, number, number, number];

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

export const FEATURE_NAMES = ['sepalLength', 'sepalWidth', 'petalLength', 'petalWidth'] as const;
export const CLASS_NAMES = ['Setosa', 'Versicolor', 'Virginica'] as const;
export const NUM_CLASSES = 3;
export const NUM_FEATURES = 4;

// ---------------------------------------------------------------------------
// Raw Data
// ---------------------------------------------------------------------------

const RAW_DATA: readonly [number, number, number, number, IrisLabel][] = [
    // ——— Iris-setosa (50 samples) ———
    [5.1, 3.5, 1.4, 0.2, IrisLabel.Setosa],
    [4.9, 3.0, 1.4, 0.2, IrisLabel.Setosa],
    [4.7, 3.2, 1.3, 0.2, IrisLabel.Setosa],
    [4.6, 3.1, 1.5, 0.2, IrisLabel.Setosa],
    [5.0, 3.6, 1.4, 0.2, IrisLabel.Setosa],
    [5.4, 3.9, 1.7, 0.4, IrisLabel.Setosa],
    [4.6, 3.4, 1.4, 0.3, IrisLabel.Setosa],
    [5.0, 3.4, 1.5, 0.2, IrisLabel.Setosa],
    [4.4, 2.9, 1.4, 0.2, IrisLabel.Setosa],
    [4.9, 3.1, 1.5, 0.1, IrisLabel.Setosa],
    [5.4, 3.7, 1.5, 0.2, IrisLabel.Setosa],
    [4.8, 3.4, 1.6, 0.2, IrisLabel.Setosa],
    [4.8, 3.0, 1.4, 0.1, IrisLabel.Setosa],
    [4.3, 3.0, 1.1, 0.1, IrisLabel.Setosa],
    [5.8, 4.0, 1.2, 0.2, IrisLabel.Setosa],
    [5.7, 4.4, 1.5, 0.4, IrisLabel.Setosa],
    [5.4, 3.9, 1.3, 0.4, IrisLabel.Setosa],
    [5.1, 3.5, 1.4, 0.3, IrisLabel.Setosa],
    [5.7, 3.8, 1.7, 0.3, IrisLabel.Setosa],
    [5.1, 3.8, 1.5, 0.3, IrisLabel.Setosa],
    [5.4, 3.4, 1.7, 0.2, IrisLabel.Setosa],
    [5.1, 3.7, 1.5, 0.4, IrisLabel.Setosa],
    [4.6, 3.6, 1.0, 0.2, IrisLabel.Setosa],
    [5.1, 3.3, 1.7, 0.5, IrisLabel.Setosa],
    [4.8, 3.4, 1.9, 0.2, IrisLabel.Setosa],
    [5.0, 3.0, 1.6, 0.2, IrisLabel.Setosa],
    [5.0, 3.4, 1.6, 0.4, IrisLabel.Setosa],
    [5.2, 3.5, 1.5, 0.2, IrisLabel.Setosa],
    [5.2, 3.4, 1.4, 0.2, IrisLabel.Setosa],
    [4.7, 3.2, 1.6, 0.2, IrisLabel.Setosa],
    [4.8, 3.1, 1.6, 0.2, IrisLabel.Setosa],
    [5.4, 3.4, 1.5, 0.4, IrisLabel.Setosa],
    [5.2, 4.1, 1.5, 0.1, IrisLabel.Setosa],
    [5.5, 4.2, 1.4, 0.2, IrisLabel.Setosa],
    [4.9, 3.1, 1.5, 0.2, IrisLabel.Setosa],
    [5.0, 3.2, 1.2, 0.2, IrisLabel.Setosa],
    [5.5, 3.5, 1.3, 0.2, IrisLabel.Setosa],
    [4.9, 3.6, 1.4, 0.1, IrisLabel.Setosa],
    [4.4, 3.0, 1.3, 0.2, IrisLabel.Setosa],
    [5.1, 3.4, 1.5, 0.2, IrisLabel.Setosa],
    [5.0, 3.5, 1.3, 0.3, IrisLabel.Setosa],
    [4.5, 2.3, 1.3, 0.3, IrisLabel.Setosa],
    [4.4, 3.2, 1.3, 0.2, IrisLabel.Setosa],
    [5.0, 3.5, 1.6, 0.6, IrisLabel.Setosa],
    [5.1, 3.8, 1.9, 0.4, IrisLabel.Setosa],
    [4.8, 3.0, 1.4, 0.3, IrisLabel.Setosa],
    [5.1, 3.8, 1.6, 0.2, IrisLabel.Setosa],
    [4.6, 3.2, 1.4, 0.2, IrisLabel.Setosa],
    [5.3, 3.7, 1.5, 0.2, IrisLabel.Setosa],
    [5.0, 3.3, 1.4, 0.2, IrisLabel.Setosa],
    // ——— Iris-versicolor (50 samples) ———
    [7.0, 3.2, 4.7, 1.4, IrisLabel.Versicolor],
    [6.4, 3.2, 4.5, 1.5, IrisLabel.Versicolor],
    [6.9, 3.1, 4.9, 1.5, IrisLabel.Versicolor],
    [5.5, 2.3, 4.0, 1.3, IrisLabel.Versicolor],
    [6.5, 2.8, 4.6, 1.5, IrisLabel.Versicolor],
    [5.7, 2.8, 4.5, 1.3, IrisLabel.Versicolor],
    [6.3, 3.3, 4.7, 1.6, IrisLabel.Versicolor],
    [4.9, 2.4, 3.3, 1.0, IrisLabel.Versicolor],
    [6.6, 2.9, 4.6, 1.3, IrisLabel.Versicolor],
    [5.2, 2.7, 3.9, 1.4, IrisLabel.Versicolor],
    [5.0, 2.0, 3.5, 1.0, IrisLabel.Versicolor],
    [5.9, 3.0, 4.2, 1.5, IrisLabel.Versicolor],
    [6.0, 2.2, 4.0, 1.0, IrisLabel.Versicolor],
    [6.1, 2.9, 4.7, 1.4, IrisLabel.Versicolor],
    [5.6, 2.9, 3.6, 1.3, IrisLabel.Versicolor],
    [6.7, 3.1, 4.4, 1.4, IrisLabel.Versicolor],
    [5.6, 3.0, 4.5, 1.5, IrisLabel.Versicolor],
    [5.8, 2.7, 4.1, 1.0, IrisLabel.Versicolor],
    [6.2, 2.2, 4.5, 1.5, IrisLabel.Versicolor],
    [5.6, 2.5, 3.9, 1.1, IrisLabel.Versicolor],
    [5.9, 3.2, 4.8, 1.8, IrisLabel.Versicolor],
    [6.1, 2.8, 4.0, 1.3, IrisLabel.Versicolor],
    [6.3, 2.5, 4.9, 1.5, IrisLabel.Versicolor],
    [6.1, 2.8, 4.7, 1.2, IrisLabel.Versicolor],
    [6.4, 2.9, 4.3, 1.3, IrisLabel.Versicolor],
    [6.6, 3.0, 4.4, 1.4, IrisLabel.Versicolor],
    [6.8, 2.8, 4.8, 1.4, IrisLabel.Versicolor],
    [6.7, 3.0, 5.0, 1.7, IrisLabel.Versicolor],
    [6.0, 2.9, 4.5, 1.5, IrisLabel.Versicolor],
    [5.7, 2.6, 3.5, 1.0, IrisLabel.Versicolor],
    [5.5, 2.4, 3.8, 1.1, IrisLabel.Versicolor],
    [5.5, 2.4, 3.7, 1.0, IrisLabel.Versicolor],
    [5.8, 2.7, 3.9, 1.2, IrisLabel.Versicolor],
    [6.0, 2.7, 5.1, 1.6, IrisLabel.Versicolor],
    [5.4, 3.0, 4.5, 1.5, IrisLabel.Versicolor],
    [6.0, 3.4, 4.5, 1.6, IrisLabel.Versicolor],
    [6.7, 3.1, 4.7, 1.5, IrisLabel.Versicolor],
    [6.3, 2.3, 4.4, 1.3, IrisLabel.Versicolor],
    [5.6, 3.0, 4.1, 1.3, IrisLabel.Versicolor],
    [5.5, 2.5, 4.0, 1.3, IrisLabel.Versicolor],
    [5.5, 2.6, 4.4, 1.2, IrisLabel.Versicolor],
    [6.1, 3.0, 4.6, 1.4, IrisLabel.Versicolor],
    [5.8, 2.6, 4.0, 1.2, IrisLabel.Versicolor],
    [5.0, 2.3, 3.3, 1.0, IrisLabel.Versicolor],
    [5.6, 2.7, 4.2, 1.3, IrisLabel.Versicolor],
    [5.7, 3.0, 4.2, 1.2, IrisLabel.Versicolor],
    [5.7, 2.9, 4.2, 1.3, IrisLabel.Versicolor],
    [6.2, 2.9, 4.3, 1.3, IrisLabel.Versicolor],
    [5.1, 2.5, 3.0, 1.1, IrisLabel.Versicolor],
    [5.7, 2.8, 4.1, 1.3, IrisLabel.Versicolor],
    // ——— Iris-virginica (50 samples) ———
    [6.3, 3.3, 6.0, 2.5, IrisLabel.Virginica],
    [5.8, 2.7, 5.1, 1.9, IrisLabel.Virginica],
    [7.1, 3.0, 5.9, 2.1, IrisLabel.Virginica],
    [6.3, 2.9, 5.6, 1.8, IrisLabel.Virginica],
    [6.5, 3.0, 5.8, 2.2, IrisLabel.Virginica],
    [7.6, 3.0, 6.6, 2.1, IrisLabel.Virginica],
    [4.9, 2.5, 4.5, 1.7, IrisLabel.Virginica],
    [7.3, 2.9, 6.3, 1.8, IrisLabel.Virginica],
    [6.7, 2.5, 5.8, 1.8, IrisLabel.Virginica],
    [7.2, 3.6, 6.1, 2.5, IrisLabel.Virginica],
    [6.5, 3.2, 5.1, 2.0, IrisLabel.Virginica],
    [6.4, 2.7, 5.3, 1.9, IrisLabel.Virginica],
    [6.8, 3.0, 5.5, 2.1, IrisLabel.Virginica],
    [5.7, 2.5, 5.0, 2.0, IrisLabel.Virginica],
    [5.8, 2.8, 5.1, 2.4, IrisLabel.Virginica],
    [6.4, 3.2, 5.3, 2.3, IrisLabel.Virginica],
    [6.5, 3.0, 5.5, 1.8, IrisLabel.Virginica],
    [7.7, 3.8, 6.7, 2.2, IrisLabel.Virginica],
    [7.7, 2.6, 6.9, 2.3, IrisLabel.Virginica],
    [6.0, 2.2, 5.0, 1.5, IrisLabel.Virginica],
    [6.9, 3.2, 5.7, 2.3, IrisLabel.Virginica],
    [5.6, 2.8, 4.9, 2.0, IrisLabel.Virginica],
    [7.7, 2.8, 6.7, 2.0, IrisLabel.Virginica],
    [6.3, 2.7, 4.9, 1.8, IrisLabel.Virginica],
    [6.7, 3.3, 5.7, 2.1, IrisLabel.Virginica],
    [7.2, 3.2, 6.0, 1.8, IrisLabel.Virginica],
    [6.2, 2.8, 4.8, 1.8, IrisLabel.Virginica],
    [6.1, 3.0, 4.9, 1.8, IrisLabel.Virginica],
    [6.4, 2.8, 5.6, 2.1, IrisLabel.Virginica],
    [7.2, 3.0, 5.8, 1.6, IrisLabel.Virginica],
    [7.4, 2.8, 6.1, 1.9, IrisLabel.Virginica],
    [7.9, 3.8, 6.4, 2.0, IrisLabel.Virginica],
    [6.4, 2.8, 5.6, 2.2, IrisLabel.Virginica],
    [6.3, 2.8, 5.1, 1.5, IrisLabel.Virginica],
    [6.1, 2.6, 5.6, 1.4, IrisLabel.Virginica],
    [7.7, 3.0, 6.1, 2.3, IrisLabel.Virginica],
    [6.3, 3.4, 5.6, 2.4, IrisLabel.Virginica],
    [6.4, 3.1, 5.5, 1.8, IrisLabel.Virginica],
    [6.0, 3.0, 4.8, 1.8, IrisLabel.Virginica],
    [6.9, 3.1, 5.4, 2.1, IrisLabel.Virginica],
    [6.7, 3.1, 5.6, 2.4, IrisLabel.Virginica],
    [6.9, 3.1, 5.1, 2.3, IrisLabel.Virginica],
    [5.8, 2.7, 5.1, 1.9, IrisLabel.Virginica],
    [6.8, 3.2, 5.9, 2.3, IrisLabel.Virginica],
    [6.7, 3.3, 5.7, 2.5, IrisLabel.Virginica],
    [6.7, 3.0, 5.2, 2.3, IrisLabel.Virginica],
    [6.3, 2.5, 5.0, 1.9, IrisLabel.Virginica],
    [6.5, 3.0, 5.2, 2.0, IrisLabel.Virginica],
    [6.2, 3.4, 5.4, 2.3, IrisLabel.Virginica],
    [5.9, 3.0, 5.1, 1.8, IrisLabel.Virginica],
];

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Returns the full Iris dataset as an array of typed samples.
 * The data is embedded — no file I/O or network request required.
 */
export function loadIrisDataset(): IrisSample[] {
    return RAW_DATA.map(([sepalLength, sepalWidth, petalLength, petalWidth, label]) => ({
        sepalLength,
        sepalWidth,
        petalLength,
        petalWidth,
        label,
    }));
}

/**
 * Extracts feature arrays from samples (without labels).
 */
export function extractFeatures(samples: IrisSample[]): IrisFeatures[] {
    return samples.map((s) => [s.sepalLength, s.sepalWidth, s.petalLength, s.petalWidth]);
}

/**
 * Extracts label array from samples.
 */
export function extractLabels(samples: IrisSample[]): IrisLabel[] {
    return samples.map((s) => s.label);
}
