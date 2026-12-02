import assert from "node:assert/strict";

/** Resolves once `condition` holds, checking every 10 ms; fails once `ms` of wall-clock time have passed. */
export async function until(condition: () => boolean, what: string, ms = 5000): Promise<void> {
	const deadline = Date.now() + ms;
	while (!condition()) {
		if (Date.now() >= deadline) assert.fail(`timed out after ${ms}ms waiting for ${what}`);
		await new Promise((resolve) => setTimeout(resolve, 10));
	}
}
