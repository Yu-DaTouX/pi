/**
 * Classifies user-role messages that a host (Inkstone) injected automatically, so compaction does not keep them as the user's own words.
 * Keep in sync with Inkstone's resources/pi-extensions/host-message.js; Inkstone's test-host-message.mjs compares both.
 */

export type HostMessageKind =
	| "subagent-notice"
	| "session-message"
	| "continuation"
	| "quota-resume"
	| "host-notice"
	| "parent-followup"
	| "fork-directive"
	| "side-question";

const SUBAGENT_NOTICE = /^\s*<subagent-notification\b/;
const SESSION_MESSAGE = /^\s*<session-message\b/;
const CONTINUATION = /^\s*\[(?:循环恢复|模型错误恢复|额度换号) · 自动继续|^\s*\[Auto-continue 1\/1\]/;
const QUOTA_RESUME = /^\s*额度已恢复，请从上一轮中断的地方继续完成任务。\s*$/;
// The last two heads come from older host versions and still appear in old sessions.
const HOST_NOTICE = /^\s*\[(?:砚宿主通知：|Inkstone host notice:|系统通知：|System notice:)/;
const WRAP_UP = /^\s*【宿主提示】[\s\S]*不要再调用任何工具，立刻用已有的资料交出结论/;
const PARENT_FOLLOWUP = /^\s*【主会话追加】/;
const FORK_DIRECTIVE = /^\s*<fork-directive>\r?\n[\s\S]*\r?\n<\/fork-directive>\s*$/;
const SIDE_QUESTION = /^\s*<side-question>\r?\n[\s\S]*\r?\n<\/side-question>\s*$/;

/** Returns the kind of host-injected message, or null for a message the user wrote. */
export function classifyHostMessage(text: string): HostMessageKind | null {
	if (!text) return null;
	if (SUBAGENT_NOTICE.test(text)) return "subagent-notice";
	if (SESSION_MESSAGE.test(text)) return "session-message";
	if (CONTINUATION.test(text)) return "continuation";
	if (QUOTA_RESUME.test(text)) return "quota-resume";
	if (HOST_NOTICE.test(text) || WRAP_UP.test(text)) return "host-notice";
	if (PARENT_FOLLOWUP.test(text)) return "parent-followup";
	if (FORK_DIRECTIVE.test(text)) return "fork-directive";
	if (SIDE_QUESTION.test(text)) return "side-question";
	return null;
}

/**
 * Whether a host message carries task content from another session (a subagent report, a message between sessions, the parent's follow-up or fork task)
 * that compaction should keep, labelled as not coming from the user. Other host messages are dropped.
 */
export function isOtherSessionMessage(kind: HostMessageKind): boolean {
	return (
		kind === "subagent-notice" ||
		kind === "session-message" ||
		kind === "parent-followup" ||
		kind === "fork-directive"
	);
}
