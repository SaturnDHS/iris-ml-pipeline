/**
 * Entry Point — Iris ML Pipeline
 *
 * Run: npm start
 */

import { runPipeline } from './pipeline/pipeline';

async function main(): Promise<void> {
    try {
        await runPipeline();
    } catch (error) {
        console.error('❌ Pipeline failed:', error);
        process.exit(1);
    }
}

main();
