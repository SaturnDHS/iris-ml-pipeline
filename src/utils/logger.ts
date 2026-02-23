/**
 * Simple structured logger.
 *
 * In production ML systems, structured logging is essential for debugging
 * training runs, tracking experiments, and monitoring model performance.
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export enum LogLevel {
    DEBUG = 0,
    INFO = 1,
    WARN = 2,
    ERROR = 3,
}

interface LogEntry {
    timestamp: string;
    level: string;
    component: string;
    message: string;
}

// ---------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------

export class Logger {
    private level: LogLevel;
    private component: string;

    constructor(component: string, level: LogLevel = LogLevel.INFO) {
        this.component = component;
        this.level = level;
    }

    private log(level: LogLevel, levelName: string, message: string): void {
        if (level < this.level) return;

        const entry: LogEntry = {
            timestamp: new Date().toISOString(),
            level: levelName,
            component: this.component,
            message,
        };

        const prefix = `[${entry.timestamp}] [${entry.level}] [${entry.component}]`;

        switch (level) {
            case LogLevel.ERROR:
                console.error(`${prefix} ${message}`);
                break;
            case LogLevel.WARN:
                console.warn(`${prefix} ${message}`);
                break;
            default:
                console.log(`${prefix} ${message}`);
        }
    }

    debug(message: string): void {
        this.log(LogLevel.DEBUG, 'DEBUG', message);
    }

    info(message: string): void {
        this.log(LogLevel.INFO, 'INFO', message);
    }

    warn(message: string): void {
        this.log(LogLevel.WARN, 'WARN', message);
    }

    error(message: string): void {
        this.log(LogLevel.ERROR, 'ERROR', message);
    }
}
