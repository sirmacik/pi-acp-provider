/**
 * Native Pi display for tool calls that an ACP agent runs itself.
 *
 * Pi only draws tool rows for tool calls in an assistant message. The provider
 * therefore ends each Pi message at an ACP `tool_call` with a `toolCall` block
 * for {@link ACP_TOOL_NAME}. Pi "executes" that mirror tool, which waits for the
 * agent's final report of the call and returns it, and then calls the provider
 * again, which continues the same ACP turn. The tool hides its own declaration
 * (`prepareLoadout`), so no model is ever offered it.
 *
 * WHY: a row Pi waits on is ended early, with the agent's report so far, when the agent calls one of
 * Pi's own tools meanwhile: Pi can only run that call once the row returns, and the agent waits on it.
 * Later reports of the call are not shown; the stored result says it was still running.
 */

import { generateDiffString, renderDiff, type ToolDefinition } from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { isFinalStatus, type AcpToolContent, type AcpToolDiff, type AcpToolLocation, type ToolCallStatus } from "./acp.ts";

export const ACP_TOOL_NAME = "acp_tool";

/** Arguments of a mirrored call, as stored in the transcript. */
export interface AcpToolArgs {
	agent: string;
	title: string;
	kind?: string;
	locations?: AcpToolLocation[];
	input?: unknown;
}

export type AcpToolDetails = {
	status: ToolCallStatus | "unknown";
	diffs: { path: string; diff: string; created: boolean }[];
	output: string;
	terminals: string[];
	/** The row was ended before the agent finished the call, so Pi could run one of its own tools. */
	handedOff?: true;
};

/** What the agent last reported about one call. */
export interface AcpToolState {
	status: ToolCallStatus | undefined;
	content: AcpToolContent;
	rawOutput: unknown;
	/** Set when the row was ended early for a Pi tool call (see the header). */
	handedOff?: boolean;
}

/** Resolves a mirrored call: its final state once the agent reports one, streaming partial states before. */
export type AwaitTool = (
	toolCallId: string,
	signal: AbortSignal | undefined,
	onPartial: (state: AcpToolState) => void,
) => Promise<AcpToolState>;

const MAX_INPUT_CHARS = 4000;
const MAX_OUTPUT_CHARS = 64_000;
const COLLAPSED_LINES = 12;

const REDACTED = "[redacted]";
/** Keys whose values are credentials, whatever their shape. */
const SECRET_KEY = /(?:pass(?:word|wd|phrase)|secret|token|api[-_]?key|access[-_]?key|private[-_]?key|credentials?|authori[sz]ation|cookie|session[-_]?id)$|^(?:auth|pass)$/i;
/** Headers whose whole value is a credential. */
const SECRET_HEADER = String.raw`(?:proxy-)?authorization|(?:set-)?cookie|x-api-key|api-key|x-auth-token`;
/** A credential's value: a quoted one whole up to its closing quote, escapes included, else one bare token. */
const SECRET_VALUE = String.raw`(?:(?<quote>["'])(?:\\.|(?!\k<quote>)[^\\\r\n])*\k<quote>?|[^\s"'&;,]+)`;
/** Credentials written inline: auth headers, and `key=value` or `key: value` pairs with a secret-looking key. */
// WARN: every pattern must stay linear in the text length: no unanchored repeated prefix before a literal
// (a `[\w-]*` before the key name made a long hex or base64url run take seconds), so a match starts at
// a literal and each repetition is followed by something it cannot also match.
const SECRET_TEXT = [
	// WHY: a header's value runs to the quote that opened it (shell `-H 'Cookie: a=1; b=2'`), escaped quotes
	// included, or else to the end of the line, so multi-part values (Digest parameters, cookie lists) go whole.
	new RegExp(String.raw`((["'])(?:${SECRET_HEADER})\s*:\s*)(?:\\.|(?!\2)[^\\\r\n])*`, "gi"),
	new RegExp(String.raw`((?<![\w'"-])(?:${SECRET_HEADER})\s*:\s*)(?!\[redacted\])[^\r\n]*`, "gi"),
	new RegExp(String.raw`\b((?:proxy-)?authorization\s*=\s*)${SECRET_VALUE}`, "gi"),
	/\b(bearer\s+)[A-Za-z0-9._~+/=-]+/gi,
	// WHY: a quoted value goes whole (`password="alpha beta"`).
	new RegExp(String.raw`((?:pass(?:word|wd)|secret|token|api[-_]?key|access[-_]?key|private[-_]?key|credentials?)["']?\s*[=:]\s*)${SECRET_VALUE}`, "gi"),
	/(\/\/[^/\s:@]+:)[^@\s/]+(?=@)/g,
];

/** `text` with inline credentials replaced. */
export function redactSecrets(text: string): string {
	return SECRET_TEXT.reduce(
		(redacted, pattern) =>
			redacted.replace(pattern, (...match: unknown[]) => {
				const groups = match.at(-1);
				const quote = typeof groups === "object" && groups !== null ? (groups as { quote?: string }).quote : undefined;
				return `${match[1] as string}${quote ? `${quote}${REDACTED}${quote}` : REDACTED}`;
			}),
		text,
	);
}

/**
 * `rawInput` for the transcript: likely credentials redacted, dropped when too large to be worth keeping.
 * WHY: Pi saves tool-call arguments in its session file, and agent tool inputs (shell commands, env)
 * often carry tokens; the row only needs the input to show it expanded.
 */
export function compactInput(rawInput: unknown): unknown {
	if (rawInput === undefined) return undefined;
	try {
		// WHY: an input too large to keep is dropped before redaction, so a huge input costs no regex time.
		const plain = JSON.stringify(rawInput);
		if (plain === undefined || plain.length > MAX_INPUT_CHARS) return undefined;
		const json = JSON.stringify(rawInput, (key, value: unknown) => {
			if (key && SECRET_KEY.test(key) && value !== null && value !== undefined && value !== "") return REDACTED;
			return typeof value === "string" ? redactSecrets(value) : value;
		});
		return json !== undefined && json.length <= MAX_INPUT_CHARS ? JSON.parse(json) : undefined;
	} catch {
		return undefined;
	}
}

function rawOutputText(rawOutput: unknown): string {
	if (rawOutput === undefined || rawOutput === null) return "";
	if (typeof rawOutput === "string") return rawOutput;
	if (typeof rawOutput === "object" && "output" in rawOutput && typeof rawOutput.output === "string") return rawOutput.output;
	return jsonText(rawOutput) ?? "";
}

/** WHY: tool input and output are whatever the agent sent; a cycle or BigInt must not break the row. */
function jsonText(value: unknown): string | undefined {
	try {
		return JSON.stringify(value, null, 2);
	} catch {
		return undefined;
	}
}

function cap(text: string): string {
	return text.length > MAX_OUTPUT_CHARS ? `${text.slice(0, MAX_OUTPUT_CHARS)}\n… (output truncated)` : text;
}

function toDetailDiff(diff: AcpToolDiff): AcpToolDetails["diffs"][number] {
	return { path: diff.path, diff: generateDiffString(diff.oldText ?? "", diff.newText).diff, created: diff.oldText === null };
}

/** The tool result Pi stores: text for any model that later reads the transcript, details for the renderers. */
export function toToolResult(state: AcpToolState, partial = false) {
	const output = cap(state.content.text.join("\n") || rawOutputText(state.rawOutput));
	const stillRunning = !partial && state.handedOff === true && !isFinalStatus(state.status);
	const details: AcpToolDetails = {
		status: state.status ?? "unknown",
		diffs: state.content.diffs.map(toDetailDiff),
		output,
		terminals: state.content.terminals,
		...(stillRunning ? { handedOff: true as const } : {}),
	};
	const lines = [
		...state.content.diffs.map((diff) => `${diff.oldText === null ? "created" : "edited"} ${diff.path}`),
		...(output ? [output] : []),
		...(stillRunning ? [HANDED_OFF_NOTE] : []),
	];
	const failed = !partial && state.status === "failed";
	const text = lines.join("\n") || (failed ? "The agent reported this tool call as failed." : "Done.");
	return { content: [{ type: "text" as const, text }], details, ...(failed ? { isError: true } : {}) };
}

const HANDED_OFF_NOTE = "[The agent was still running this tool call when Pi took over to run one of its own tools; this is its output so far.]";

type Theme = Parameters<NonNullable<ToolDefinition["renderCall"]>>[1];

function clip(text: string, expanded: boolean, theme: Theme): string {
	const lines = text.split("\n");
	if (expanded || lines.length <= COLLAPSED_LINES) return text;
	const hidden = lines.length - COLLAPSED_LINES;
	return `${lines.slice(0, COLLAPSED_LINES).join("\n")}\n${theme.fg("muted", `… ${hidden} more lines (expand to see all)`)}`;
}

export function createAcpToolDefinition(awaitTool: AwaitTool) {
	const definition: ToolDefinition = {
		name: ACP_TOOL_NAME,
		label: "ACP agent tool",
		description: "Shows a tool call that an ACP agent ran itself. Never call this tool.",
		parameters: Type.Object({}, { additionalProperties: true }),
		prepareLoadout: () => ({ hiddenDeclarations: [ACP_TOOL_NAME] }),
		async execute(toolCallId, _params, signal, onUpdate) {
			const final = await awaitTool(toolCallId, signal, (state) => onUpdate?.(toToolResult(state, true)));
			return toToolResult(final);
		},
		renderCall(rawArgs, theme, context) {
			const args = rawArgs as AcpToolArgs;
			const kind = args.kind && args.kind !== "other" ? theme.fg("muted", `${args.kind} `) : "";
			let text = `${kind}${theme.fg("toolTitle", theme.bold(args.title || "tool"))}`;
			const paths = (args.locations ?? []).map((location) => (location.line ? `${location.path}:${location.line}` : location.path));
			const shownPaths = paths.filter((path) => !args.title?.includes(path));
			if (shownPaths.length > 0) text += ` ${theme.fg("muted", shownPaths.join(", "))}`;
			const input = context.expanded && args.input !== undefined ? jsonText(args.input) : undefined;
			if (input !== undefined) text += `\n${theme.fg("muted", input)}`;
			return new Text(text, 0, 0);
		},
		renderResult(result, { expanded, isPartial }, theme) {
			const details = result.details as AcpToolDetails | undefined;
			if (!details) return new Text("", 0, 0);
			const parts: string[] = [];
			for (const diff of details.diffs) {
				parts.push(theme.fg("muted", `${diff.created ? "created" : "edited"} ${diff.path}`));
				if (diff.diff) parts.push(clip(renderDiff(diff.diff), expanded, theme));
			}
			if (details.output) parts.push(theme.fg("toolOutput", clip(details.output.trimEnd(), expanded, theme)));
			if (!isPartial && details.status === "failed" && parts.length === 0) parts.push(theme.fg("error", "failed"));
			if (!isPartial && details.handedOff) parts.push(theme.fg("muted", "(still running when Pi took over)"));
			return new Text(parts.join("\n"), 0, 0);
		},
	};
	return definition;
}
