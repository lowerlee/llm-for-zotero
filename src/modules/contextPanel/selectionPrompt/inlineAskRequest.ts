/**
 * The model request behind an Inline Ask card: a short system message, the
 * paper and the selection as context, and the card's earlier turns as
 * history, streamed through the direct chat path (with its empty-output
 * recovery), or, for a Claude Code target, one tool-free completion through
 * the Claude bridge (no streaming; the card's history rides in the prompt).
 * One provider request scope serves every turn of one card; the
 * model is read for each turn, so a follow-up uses the model the user picked
 * in the card since the last answer.
 * No usage is recorded and nothing is saved.
 */
import { createClaudeBridgeCompletion } from "../../../claudeCode/structuredCompletion";
import type { ReasoningConfig } from "../../../shared/llm";
import type { ReaderCompletion } from "../../../shared/readerCompletion";
import type { PaperContextRef } from "../../../shared/types";
import type { callLLMStream, ChatParams } from "../../../utils/llmClient";
import {
  createProviderRequestScope,
  type ProviderRequestScope,
} from "../../../utils/providerTransport";
import {
  callDirectChatTurnWithRecovery,
  resolveEmptyModelOutcomeMessage,
} from "../directChatCompletion";
import type { InlineAskModelTarget } from "./inlineAskModel";
import type {
  InlineAskHistoryMessage,
  InlineAskTurnRunner,
} from "./inlineAskSession";

export const INLINE_ASK_SYSTEM_MESSAGE = [
  "Inline Ask: the user selected a passage in a paper they are reading and asks a quick question about it.",
  "Answer briefly and directly about the selected passage; use the surrounding paper text only to explain it.",
  "Reply in the language of the user's question.",
  "Do not add citation markers, quote tokens, or source lists.",
  "Write the answer in Markdown: short paragraphs, - bullets, **bold** for key terms, and $...$ for math.",
  "Do not use headings, tables, or ==highlights==.",
].join(" ");

export const INLINE_ASK_AREA_SYSTEM_MESSAGE = [
  "Inline Ask: the user boxed a region of a paper they are reading (a figure, table, equation or part of a page); the attached image shows exactly that region.",
  "Answer briefly and directly about what the image shows; use the paper's title only as background.",
  "Reply in the language of the user's question.",
  "Do not add citation markers, quote tokens, or source lists.",
  "Write the answer in Markdown: short paragraphs, - bullets, **bold** for key terms, and $...$ for math.",
  "Do not use headings, tables, or ==highlights==.",
].join(" ");

/** How long the card waits for the selection's surrounding text. */
export const INLINE_ASK_CONTEXT_TIMEOUT_MS = 2000;
/** How long a Claude bridge answer may take before the card gives up. */
export const INLINE_ASK_BRIDGE_TIMEOUT_MS = 60_000;
/** The most page text a card sends when it falls back to the cached page. */
export const INLINE_ASK_PAGE_TEXT_MAX_CHARS = 6000;

export function buildInlineAskContext(input: {
  paper: Pick<PaperContextRef, "title" | "firstCreator" | "year"> | null;
  selectedText: string;
  pageLabel?: string;
  surroundingText?: string;
}): string {
  const sections: string[] = [];
  const paper = input.paper;
  if (paper?.title?.trim()) {
    const byline = [paper.firstCreator?.trim(), paper.year?.trim()]
      .filter(Boolean)
      .join(", ");
    sections.push(
      `Paper: ${paper.title.trim()}${byline ? ` (${byline})` : ""}`,
    );
  }
  const where = input.pageLabel?.trim()
    ? ` (page ${input.pageLabel.trim()})`
    : "";
  sections.push(`Selected passage${where}:\n"""\n${input.selectedText}\n"""`);
  if (input.surroundingText?.trim()) {
    sections.push(
      `Surrounding text from the paper:\n"""\n${input.surroundingText.trim()}\n"""`,
    );
  }
  return sections.join("\n\n");
}

export function buildInlineAskAreaContext(input: {
  paper: Pick<PaperContextRef, "title" | "firstCreator" | "year"> | null;
  pageLabel?: string;
}): string {
  const sections: string[] = [];
  const paper = input.paper;
  if (paper?.title?.trim()) {
    const byline = [paper.firstCreator?.trim(), paper.year?.trim()]
      .filter(Boolean)
      .join(", ");
    sections.push(
      `Paper: ${paper.title.trim()}${byline ? ` (${byline})` : ""}`,
    );
  }
  const where = input.pageLabel?.trim()
    ? ` on page ${input.pageLabel.trim()}`
    : "";
  sections.push(`The attached image shows the boxed region${where}.`);
  return sections.join("\n\n");
}

/**
 * The text around the selection: the resolved anchor text when it arrives
 * within `timeoutMs`, otherwise the cached text of the selection's page.
 */
export async function resolveInlineAskSurroundingText(input: {
  resolveAnchorText: () => Promise<string>;
  getCachedPageText: () => string;
  timeoutMs: number;
}): Promise<string> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<string>((resolve) => {
    timer = setTimeout(() => resolve(""), input.timeoutMs);
  });
  let anchorText = "";
  try {
    anchorText = await Promise.race([
      input.resolveAnchorText().catch(() => ""),
      timeout,
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
  if (anchorText.trim()) return anchorText.trim();
  try {
    return (input.getCachedPageText() || "")
      .trim()
      .slice(0, INLINE_ASK_PAGE_TEXT_MAX_CHARS);
  } catch {
    return "";
  }
}

/** The bridge takes one prompt, so context and earlier turns are folded in. */
export function buildInlineAskBridgePrompt(input: {
  context: string;
  history: readonly InlineAskHistoryMessage[];
  prompt: string;
}): string {
  const sections: string[] = [];
  if (input.context.trim()) sections.push(input.context.trim());
  if (input.history.length) {
    const lines = input.history.map(
      (message) =>
        `${message.role === "user" ? "User" : "Assistant"}: ${message.content}`,
    );
    sections.push(`Conversation so far:\n${lines.join("\n\n")}`);
  }
  sections.push(`User: ${input.prompt}`);
  return sections.join("\n\n");
}

export type InlineAskTurnModel = {
  target: InlineAskModelTarget;
  reasoning?: ReasoningConfig;
};

export function createInlineAskTurnRunner(input: {
  /** The model and effort for the next turn; null when none can answer. */
  getModel: () => InlineAskTurnModel | null;
  getContext: () => Promise<string>;
  /** Pictures the question is about (a boxed region); read once per card. */
  getImages?: () => Promise<string[]>;
  /** Replaces the passage system message (for a card about a picture). */
  systemMessage?: string;
  /** The card's answer when pictures need the Claude bridge and it is not used. */
  imagesNeedBridgeMessage?: string;
  /** The card's answer when getModel gives null. */
  noModelMessage?: string;
  /** Test seam: the streaming call. */
  call?: typeof callLLMStream;
  /** Test seam: the Claude bridge completion. */
  completeWithBridge?: ReaderCompletion;
}): InlineAskTurnRunner {
  const requestScope: ProviderRequestScope = createProviderRequestScope();
  let context: Promise<string> | null = null;
  let images: Promise<string[]> | null = null;
  const systemMessage = input.systemMessage ?? INLINE_ASK_SYSTEM_MESSAGE;
  return async ({ prompt, history, signal, onDelta }) => {
    const model = input.getModel();
    if (!model) return { text: "", errorMessage: input.noModelMessage || "" };
    const { target } = model;
    if (input.getImages && target.source !== "claude_bridge") {
      return { text: "", errorMessage: input.imagesNeedBridgeMessage || "" };
    }
    context ||= input.getContext().catch(() => "");
    if (target.source === "claude_bridge") {
      const complete =
        input.completeWithBridge ?? createClaudeBridgeCompletion();
      const pictures = input.getImages
        ? await (images ||= input.getImages())
        : [];
      const result = await complete(
        buildInlineAskBridgePrompt({
          context: (await context) || "",
          history,
          prompt,
        }),
        {
          model: target.model,
          signal,
          timeoutMs: INLINE_ASK_BRIDGE_TIMEOUT_MS,
          systemMessages: [systemMessage],
          ...(pictures.length ? { images: pictures } : {}),
        },
      );
      return { text: result.text };
    }
    const request: ChatParams = {
      prompt,
      context: (await context) || undefined,
      history: history.map((message) => ({ ...message })),
      signal,
      model: target.model,
      apiBase: target.apiBase,
      apiKey: target.apiKey,
      authMode: target.authMode,
      providerProtocol: target.providerProtocol,
      reasoning: model.reasoning,
      temperature: target.advanced?.temperature,
      outputTokenLimit: target.advanced?.outputTokenLimit,
      inputTokenCap: target.advanced?.inputTokenCap,
      inputMode: target.advanced?.inputMode,
      profileOverride: target.advanced?.profileOverride as
        | ChatParams["profileOverride"]
        | undefined,
      systemMessages: [systemMessage],
      requestScope,
    };
    const outcome = await callDirectChatTurnWithRecovery({
      request,
      onDelta,
      call: input.call,
    });
    if (outcome.text.trim()) return { text: outcome.text };
    return {
      text: "",
      errorMessage: resolveEmptyModelOutcomeMessage(outcome.completion),
    };
  };
}
