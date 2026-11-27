import { assert } from "chai";
import type { RuntimeModelEntry } from "../src/utils/modelProviders";
import type { callLLMStream } from "../src/utils/llmClient";
import type {
  ReaderCompletion,
  ReaderCompletionOptions,
} from "../src/shared/readerCompletion";
import {
  resolveInlineAskModelTarget,
  type InlineAskModelRuleInput,
  type InlineAskModelTarget,
} from "../src/modules/contextPanel/selectionPrompt/inlineAskModel";
import {
  buildInlineAskBridgePrompt,
  createInlineAskTurnRunner,
  INLINE_ASK_BRIDGE_TIMEOUT_MS,
  INLINE_ASK_SYSTEM_MESSAGE,
} from "../src/modules/contextPanel/selectionPrompt/inlineAskRequest";

/**
 * Inline Ask on Claude Code: the model rule that picks the Claude bridge, and
 * the turn runner that sends one tool-free completion through it. Pure model
 * and request code; the bridge completion is a fake.
 */

function apiEntry(entryId: string): RuntimeModelEntry {
  return {
    entryId,
    groupId: `group-${entryId}`,
    model: `model-${entryId}`,
    apiBase: "https://workflow-inline-ask-bridge.invalid/v1",
    apiKey: "key",
    authMode: "api_key",
    providerProtocol: "openai_chat_compat",
    providerLabel: "Workflow provider",
    displayModelLabel: `model-${entryId}`,
    advanced: {},
  } as unknown as RuntimeModelEntry;
}

function ruleInput(
  overrides: Partial<InlineAskModelRuleInput> = {},
): InlineAskModelRuleInput {
  return {
    conversationSystem: "claude_code",
    sidebarEntry: null,
    entries: [],
    claudeCode: { runtimeModel: "sonnet" },
    codexDirect: {
      configured: false,
      runtimeModel: "",
      isModelAvailable: () => true,
    },
    ...overrides,
  };
}

const BRIDGE_TARGET: InlineAskModelTarget = {
  source: "claude_bridge",
  model: "sonnet",
  providerLabel: "Claude Code",
  displayLabel: "sonnet",
};

describe("workflow: Inline Ask Claude bridge target", function () {
  it("uses the Claude bridge with the sidebar's Claude model", function () {
    const target = resolveInlineAskModelTarget(
      ruleInput({ entries: [apiEntry("a")] }),
    );
    assert.deepEqual(target, BRIDGE_TARGET);
  });

  it("falls back to the first API entry when the Claude model is not concrete", function () {
    for (const runtimeModel of ["auto", "  ", ""]) {
      const target = resolveInlineAskModelTarget(
        ruleInput({
          claudeCode: { runtimeModel },
          entries: [apiEntry("a"), apiEntry("b")],
        }),
      );
      assert.equal(target?.source, "first_api", `model "${runtimeModel}"`);
      assert.equal(target?.model, "model-a");
    }
  });

  it("resolves nothing when Claude has no concrete model and no API entry exists", function () {
    const target = resolveInlineAskModelTarget(
      ruleInput({ claudeCode: { runtimeModel: "auto" } }),
    );
    assert.isNull(target);
  });

  it("lets an API entry picked in the card win over Claude", function () {
    const target = resolveInlineAskModelTarget(
      ruleInput({
        entries: [apiEntry("a"), apiEntry("b")],
        chosenEntryId: "b",
      }),
    );
    assert.equal(target?.source, "inline_choice");
    assert.equal(target?.model, "model-b");
  });

  it("ignores a picked entry that no longer exists", function () {
    const target = resolveInlineAskModelTarget(
      ruleInput({ entries: [apiEntry("a")], chosenEntryId: "gone" }),
    );
    assert.deepEqual(target, BRIDGE_TARGET);
  });

  it("leaves API sidebars on the sidebar's model", function () {
    const sidebarEntry = apiEntry("a");
    const target = resolveInlineAskModelTarget(
      ruleInput({
        conversationSystem: "upstream",
        sidebarEntry,
        entries: [sidebarEntry],
      }),
    );
    assert.equal(target?.source, "sidebar");
  });
});

describe("workflow: Inline Ask Claude bridge prompt", function () {
  it("folds context, earlier turns and the question into one prompt", function () {
    const prompt = buildInlineAskBridgePrompt({
      context: 'Paper: A study\n\nSelected passage:\n"""\nx\n"""',
      history: [
        { role: "user", content: "What is x?" },
        { role: "assistant", content: "x is a variable." },
      ],
      prompt: "And y?",
    });
    assert.equal(
      prompt,
      [
        'Paper: A study\n\nSelected passage:\n"""\nx\n"""',
        "Conversation so far:\nUser: What is x?\n\nAssistant: x is a variable.",
        "User: And y?",
      ].join("\n\n"),
    );
  });

  it("omits the empty sections", function () {
    assert.equal(
      buildInlineAskBridgePrompt({ context: "  ", history: [], prompt: "Hi" }),
      "User: Hi",
    );
  });
});

describe("workflow: Inline Ask Claude bridge turn", function () {
  type BridgeCall = { prompt: string; options: ReaderCompletionOptions };

  function createRunner(
    complete: ReaderCompletion,
    context = () => Promise.resolve("CONTEXT"),
  ) {
    const directCalls: unknown[] = [];
    const runner = createInlineAskTurnRunner({
      getModel: () => ({ target: BRIDGE_TARGET }),
      getContext: context,
      completeWithBridge: complete,
      call: (async (...args: unknown[]) => {
        directCalls.push(args);
        throw new Error("The direct chat path must not run");
      }) as unknown as typeof callLLMStream,
    });
    return { runner, directCalls };
  }

  it("sends one bridge completion and returns its text without streaming", async function () {
    const bridgeCalls: BridgeCall[] = [];
    const { runner, directCalls } = createRunner(async (prompt, options) => {
      bridgeCalls.push({ prompt, options });
      return { text: "It means x." };
    });
    const deltas: string[] = [];
    const signal = new AbortController().signal;

    const result = await runner({
      prompt: "What does this mean?",
      history: [],
      signal,
      onDelta: (delta) => deltas.push(delta),
    });

    assert.deepEqual(result, { text: "It means x." });
    assert.deepEqual(deltas, []);
    assert.deepEqual(directCalls, []);
    assert.lengthOf(bridgeCalls, 1);
    assert.equal(
      bridgeCalls[0].prompt,
      "CONTEXT\n\nUser: What does this mean?",
    );
    assert.equal(bridgeCalls[0].options.model, "sonnet");
    assert.equal(bridgeCalls[0].options.signal, signal);
    assert.equal(
      bridgeCalls[0].options.timeoutMs,
      INLINE_ASK_BRIDGE_TIMEOUT_MS,
    );
    assert.deepEqual(bridgeCalls[0].options.systemMessages, [
      INLINE_ASK_SYSTEM_MESSAGE,
    ]);
  });

  it("resends the card's history and reads the context once", async function () {
    const prompts: string[] = [];
    let contextReads = 0;
    const { runner } = createRunner(
      async (prompt) => {
        prompts.push(prompt);
        return { text: `answer ${prompts.length}` };
      },
      async () => {
        contextReads += 1;
        return "CONTEXT";
      },
    );

    await runner({ prompt: "First?", history: [], onDelta: () => {} });
    await runner({
      prompt: "Second?",
      history: [
        { role: "user", content: "First?" },
        { role: "assistant", content: "answer 1" },
      ],
      onDelta: () => {},
    });

    assert.equal(contextReads, 1);
    assert.equal(
      prompts[1],
      "CONTEXT\n\nConversation so far:\nUser: First?\n\nAssistant: answer 1\n\nUser: Second?",
    );
  });

  it("lets a bridge failure reach the card instead of falling back", async function () {
    const { runner, directCalls } = createRunner(async () => {
      throw new Error("503 The Claude Code bridge could not complete");
    });
    let message = "";
    try {
      await runner({ prompt: "Hi", history: [], onDelta: () => {} });
    } catch (error) {
      message = (error as Error).message;
    }
    assert.match(message, /^503 /);
    assert.deepEqual(directCalls, []);
  });
});
