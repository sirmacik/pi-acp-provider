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
/** A secret-looking key or `authorization` with its `=` or `:`, up to where the value starts. */
const SECRET_ASSIGNMENT = String.raw`\b(?:proxy-)?authorization\s*=\s*|(?:pass(?:word|wd)|secret|token|api[-_]?key|access[-_]?key|private[-_]?key|credentials?)["']?\s*[=:]\s*`;
/** Where an inline credential starts; `redactSecrets` finds where its value ends. */
// WARN: every pattern must stay linear in the text length: no unanchored repeated prefix before a literal
// (a `[\w-]*` before the key name made a long hex or base64url run take seconds), so a match starts at
// a literal and each repetition is followed by something it cannot also match.
const SECRET_START = new RegExp(
	[
		String.raw`(?<quotedHeader>["'](?:${SECRET_HEADER})\s*:\s*)`,
		String.raw`(?<header>(?<![\w'"-])(?:${SECRET_HEADER})\s*:\s*)`,
		String.raw`(?<assignment>${SECRET_ASSIGNMENT})`,
		String.raw`(?<bearer>\bbearer\s+)`,
		String.raw`(?<userinfo>\/\/[^/\s:@]+:)(?=[^@\s/]+@)`,
	].join("|"),
	"gi",
);
/** A quote at `lastIndex` that opens a credential's value rather than closing an earlier one. */
const OPENS_CREDENTIAL = new RegExp(String.raw`(?<=${SECRET_ASSIGNMENT})["']|["'](?=(?:${SECRET_HEADER})\s*:)`, "iy");
const BARE_VALUE = /[^\s"'&;,]+/y;
const SCHEME = /(bearer|basic)\s+/iy;
const BEARER_TOKEN = /[A-Za-z0-9._~+/=-]+/y;
const CREDENTIAL_AT = new RegExp(SECRET_START.source, "iy");
/** A character that starts a credential's value: not whitespace, a separator or more `=` padding. */
const VALUE_AT = /[^\s&;,=]/;
const USERINFO_PASSWORD = /[^@\s/]+/y;

/**
 * Index of the quote that closes the quoted value opened at `open`, or -1 when none does.
 * WHY: a quote that never closes is a typo or a cut text, and whatever follows it may be the value, so the value
 * runs to the end. A quote inside the value that opens another credential (`password="typo` and then
 * `KEY="body"` or `KEY='a"b'`) may start that credential instead, so the value runs on through that one's
 * value too: one of the same style takes over the scan, one of the other style is scanned whole before the
 * outer value's closing quote is looked for again. A single forward scan, so it stays linear.
 */
function quotedEnd(text: string, open: number): number {
	const quotes = [text[open]!];
	for (let index = open + 1; index < text.length; index++) {
		const char = text[index];
		if (char === "\\") {
			index++;
			continue;
		}
		if (char !== '"' && char !== "'") continue;
		OPENS_CREDENTIAL.lastIndex = index;
		const innermost = quotes.at(-1);
		if (OPENS_CREDENTIAL.test(text)) {
			if (char !== innermost) quotes.push(char);
		} else if (char === innermost) {
			quotes.pop();
			if (quotes.length === 0) return index;
		}
	}
	return -1;
}

/** End of a header value on its own line: the line, with any quoted part in it whole, even across lines. */
function headerEnd(text: string, from: number): number {
	let index = from;
	while (index < text.length && text[index] !== "\n" && text[index] !== "\r") {
		if (text[index] !== '"' && text[index] !== "'") index++;
		else {
			const close = quotedEnd(text, index);
			if (close === -1) return text.length;
			index = close + 1;
		}
	}
	return index;
}

function stickyEnd(pattern: RegExp, text: string, from: number): number | undefined {
	pattern.lastIndex = from;
	return pattern.test(text) ? pattern.lastIndex : undefined;
}

/**
 * End of the token after an auth scheme (`Bearer abc`): where a bearer token ends (leading `-` included, up to
 * a closing shell quote), or else where a credential with a value starts inside it (`--token="x"`,
 * `api_key= "x"`), which the main scan then redacts whole. Returns `from` when that credential starts the
 * token after only hyphens, so they stay and no token is taken.
 * WHY: a key with no value after it (`fixturetoken=`, `xtoken==`) is the token's own padding, not a credential;
 * so is a key inside the token with a bare word after a space (`abctoken= --host`): only a quoted value, or a
 * key that starts the token, makes a spaced `=` an assignment.
 * Each start test reads at most a key name and the whitespace around its `=`, so this stays linear.
 */
function tokenEnd(text: string, from: number): number {
	const end = stickyEnd(BEARER_TOKEN, text, from);
	if (end === undefined) return from;
	for (let index = from; index < end; index++) {
		const valueStart = stickyEnd(CREDENTIAL_AT, text, index);
		if (valueStart === undefined) continue;
		const value = text[valueStart] ?? "";
		const leading = /^-*$/.test(text.slice(from, index));
		if (!VALUE_AT.test(value)) continue;
		if (/\s/.test(text[valueStart - 1]!) && !leading && value !== '"' && value !== "'") continue;
		return leading ? from : index;
	}
	return end;
}

/**
 * End of a bare value that is an auth scheme and its token (`password=Bearer abc`), which would otherwise leave
 * the token; undefined when the value is no scheme. With no token (`tokenEnd`), the value is the scheme word.
 */
function schemeEnd(text: string, from: number): number | undefined {
	SCHEME.lastIndex = from;
	const scheme = SCHEME.exec(text);
	if (!scheme) return undefined;
	const tokenStart = from + scheme[0].length;
	const end = tokenEnd(text, tokenStart);
	return end === tokenStart ? from + scheme[1]!.length : end;
}

/**
 * `text` with inline credentials replaced: auth headers, bearer tokens, URL passwords, and `key=value` or
 * `key: value` pairs with a secret-looking key; a quoted value goes whole, across lines and escapes included.
 * WHY: one left-to-right pass, so a value already redacted is never matched again and no line-based header
 * replacement can remove the quote that closes a multi-line value before that value is found. Each value's
 * scan is consumed, so the pass stays linear.
 */
export function redactSecrets(text: string): string {
	let redacted = "";
	let copied = 0;
	SECRET_START.lastIndex = 0;
	for (let match = SECRET_START.exec(text); match; match = SECRET_START.exec(text)) {
		const valueStart = match.index + match[0].length;
		const groups = match.groups ?? {};
		let end: number | undefined;
		let replacement = REDACTED;
		if (groups.quotedHeader !== undefined) {
			const close = quotedEnd(text, match.index);
			end = close === -1 ? text.length : close;
		} else if (groups.header !== undefined) end = headerEnd(text, valueStart);
		else if (groups.bearer !== undefined) {
			const token = tokenEnd(text, valueStart);
			end = token === valueStart ? undefined : token;
		}
		else if (groups.userinfo !== undefined) end = stickyEnd(USERINFO_PASSWORD, text, valueStart);
		// WHY: an assignment with no value before a line break (`password=` then `Cookie: ...`) must not take the
		// next line's credential start as its bare value, which would leave that credential's value exposed.
		else if (/[\r\n]/.test(match[0]) && stickyEnd(CREDENTIAL_AT, text, valueStart) !== undefined) end = undefined;
		else {
			const quote = text[valueStart];
			if (quote !== '"' && quote !== "'") end = schemeEnd(text, valueStart) ?? stickyEnd(BARE_VALUE, text, valueStart);
			else {
				const close = quotedEnd(text, valueStart);
				end = close === -1 ? text.length : close + 1;
				replacement = `${quote}${REDACTED}${quote}`;
			}
		}
		if (end === undefined) {
			SECRET_START.lastIndex = match.index + 1;
			continue;
		}
		redacted += text.slice(copied, valueStart) + replacement;
		copied = end;
		SECRET_START.lastIndex = end;
	}
	return redacted + text.slice(copied);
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
