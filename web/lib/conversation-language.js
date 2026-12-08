// Presentation policy shared by MCP responses and explicit widget chat handoffs.
// A host/browser locale describes the environment, not the user's choice of
// response language. The host reads user requests from the conversation;
// the widget neither receives nor parses private conversation text.
export const WIDGET_LANGUAGE = "en";

export const CONVERSATION_LANGUAGE_GUIDANCE = "DEEPBOM response language: honor the user's explicit response-language request for its stated scope, including an ongoing preference until changed. Otherwise use the language of the latest substantive user-authored question. If that question is too short or mixed to establish a language reliably, keep the previously established user language; use English only when no user language can be established. Automatically generated follow-ups and app actions do not change the established language. Do not infer the user's language from browser or host locale, location, filenames, code, or model metadata. Use the chosen language consistently for explanations and table headings. Preserve exact evidence values, code identifiers, and the English UI labels when referring to controls such as Report in chat.";

export function withConversationLanguage(message) {
  return `${CONVERSATION_LANGUAGE_GUIDANCE}\n\n${message}`;
}
