/**
 * Evaluation Metrics
 *
 * Implements key classification metrics from scratch to demonstrate
 * deep understanding of how these concepts work under the hood.
 */

import { CLASS_NAMES, NUM_CLASSES } from '../data/irisDataset';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ConfusionMatrix {
    /** matrix[actual][predicted] = count */
    matrix: number[][];
    classNames: readonly string[];
}

export interface ClassMetrics {
    className: string;
    precision: number;
    recall: number;
    f1Score: number;
    support: number;
}

export interface EvaluationReport {
    accuracy: number;
    confusionMatrix: ConfusionMatrix;
    perClassMetrics: ClassMetrics[];
    macroF1: number;
}

// ---------------------------------------------------------------------------
// Accuracy
// ---------------------------------------------------------------------------

/**
 * Computes accuracy = correct / total.
 *
 * Simple but essential — gives the overall proportion of correct predictions.
 * Can be misleading on imbalanced datasets (Iris is balanced, so it's fine here).
 */
export function computeAccuracy(predicted: number[], actual: number[]): number {
    if (predicted.length !== actual.length || predicted.length === 0) {
        throw new Error('Predicted and actual arrays must have the same non-zero length');
    }
    let correct = 0;
    for (let i = 0; i < predicted.length; i++) {
        if (predicted[i] === actual[i]) correct++;
    }
    return correct / predicted.length;
}

// ---------------------------------------------------------------------------
// Confusion Matrix
// ---------------------------------------------------------------------------

/**
 * Builds a confusion matrix: matrix[actual][predicted] = count.
 *
 * WHY: A confusion matrix shows WHERE the model makes mistakes.
 * Much more informative than accuracy alone.
 */
export function buildConfusionMatrix(
    predicted: number[],
    actual: number[],
    numClasses: number = NUM_CLASSES,
): ConfusionMatrix {
    const matrix: number[][] = Array.from({ length: numClasses }, () =>
        new Array<number>(numClasses).fill(0),
    );

    for (let i = 0; i < predicted.length; i++) {
        matrix[actual[i]][predicted[i]]++;
    }

    return { matrix, classNames: CLASS_NAMES };
}

// ---------------------------------------------------------------------------
// Precision, Recall, F1
// ---------------------------------------------------------------------------

/**
 * Computes per-class precision, recall, and F1 score.
 *
 * - Precision = TP / (TP + FP) → "Of the ones I said were X, how many really were?"
 * - Recall = TP / (TP + FN)    → "Of all the actual X, how many did I find?"
 * - F1 = 2 * (P * R) / (P + R) → harmonic mean of precision and recall
 */
export function computePerClassMetrics(cm: ConfusionMatrix): ClassMetrics[] {
    const n = cm.matrix.length;
    const metrics: ClassMetrics[] = [];

    for (let c = 0; c < n; c++) {
        // True positives for class c
        const tp = cm.matrix[c][c];

        // False positives = column sum minus TP
        let fp = 0;
        for (let i = 0; i < n; i++) {
            if (i !== c) fp += cm.matrix[i][c];
        }

        // False negatives = row sum minus TP
        let fn = 0;
        for (let j = 0; j < n; j++) {
            if (j !== c) fn += cm.matrix[c][j];
        }

        // Support = total actual samples of this class
        const support = tp + fn;

        const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
        const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
        const f1Score = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);

        metrics.push({
            className: cm.classNames[c] ?? `Class ${c}`,
            precision,
            recall,
            f1Score,
            support,
        });
    }

    return metrics;
}

// ---------------------------------------------------------------------------
// Full Report
// ---------------------------------------------------------------------------

/**
 * Generates a complete evaluation report.
 */
export function generateReport(predicted: number[], actual: number[]): EvaluationReport {
    const accuracy = computeAccuracy(predicted, actual);
    const confusionMatrix = buildConfusionMatrix(predicted, actual);
    const perClassMetrics = computePerClassMetrics(confusionMatrix);
    const macroF1 = perClassMetrics.reduce((sum, m) => sum + m.f1Score, 0) / perClassMetrics.length;

    return { accuracy, confusionMatrix, perClassMetrics, macroF1 };
}

// ---------------------------------------------------------------------------
// Pretty Print
// ---------------------------------------------------------------------------

/**
 * Formats the evaluation report as a readable string for console output.
 */
export function formatReport(report: EvaluationReport): string {
    const lines: string[] = [];

    lines.push('');
    lines.push('═══════════════════════════════════════════════════');
    lines.push('              📊 EVALUATION REPORT                ');
    lines.push('═══════════════════════════════════════════════════');
    lines.push('');
    lines.push(`  Overall Accuracy : ${(report.accuracy * 100).toFixed(1)}%`);
    lines.push(`  Macro F1 Score   : ${(report.macroF1 * 100).toFixed(1)}%`);
    lines.push('');

    // Confusion matrix
    lines.push('  ┌─── Confusion Matrix ───────────────────────┐');
    lines.push('  │           Predicted →                      │');
    const header =
        '  │ Actual ↓  ' +
        report.confusionMatrix.classNames.map((n) => n.padStart(10)).join(' ') +
        '  │';
    lines.push(header);
    lines.push('  │' + '─'.repeat(header.length - 5) + '│');

    for (let i = 0; i < report.confusionMatrix.matrix.length; i++) {
        const row = report.confusionMatrix.matrix[i];
        const name = report.confusionMatrix.classNames[i].padEnd(10);
        const vals = row.map((v) => String(v).padStart(10)).join(' ');
        lines.push(`  │ ${name}  ${vals}  │`);
    }
    lines.push('  └' + '─'.repeat(header.length - 4) + '┘');
    lines.push('');

    // Per-class metrics
    lines.push('  Per-Class Metrics:');
    lines.push(
        '  ' +
        'Class'.padEnd(12) +
        'Precision'.padStart(10) +
        'Recall'.padStart(10) +
        'F1'.padStart(10) +
        'Support'.padStart(10),
    );
    lines.push('  ' + '─'.repeat(52));
    for (const m of report.perClassMetrics) {
        lines.push(
            '  ' +
            m.className.padEnd(12) +
            `${(m.precision * 100).toFixed(1)}%`.padStart(10) +
            `${(m.recall * 100).toFixed(1)}%`.padStart(10) +
            `${(m.f1Score * 100).toFixed(1)}%`.padStart(10) +
            String(m.support).padStart(10),
        );
    }
    lines.push('');
    lines.push('═══════════════════════════════════════════════════');

    return lines.join('\n');
}
