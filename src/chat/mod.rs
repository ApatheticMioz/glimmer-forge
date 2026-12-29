//! Compiled Zero-Alloc Muse ATEM Chat Template Renderer + Incremental
//! Message Chunking, Multi-Segment Schema-Aware `<atem:function_calls>` Parser,
//! Chunk-Safe Streaming State Machine, and Fast Top-64 JSON Grammar Mask.
//!
//! Matches Meta Muse Glimmer 1.5's GGUF `tokenizer.chat_template` without
//! quadratic Jinja stalls. Public surface is re-exported here so callers
//! keep using `crate::chat::*`.

mod atem_grammar;
mod atem_parser;
mod atem_tags;
mod control;
mod json_guard;
mod raw_turn_cache;
mod render_tools;
mod schema;
mod stream;
mod template;

#[allow(unused_imports)]
pub use atem_grammar::{atem_grammar_enabled, build_atem_tool_grammar};
#[allow(unused_imports)]
pub use atem_parser::{parse_assistant_output_ex, parse_assistant_tokens_ex, ParsedAssistantOutput, ParsedToolCall};
#[allow(unused_imports)]
pub use control::{
    declared_tool_names, normalize_duplicated_tool_name, ChatMessage, MuseControlIds,
    MUSE_FALLBACK_EOM_ID, MUSE_FALLBACK_EOT_ID, MUSE_FALLBACK_MESSAGE_ID,
    MUSE_FALLBACK_START_ID,
};
#[allow(unused_imports)]
pub use json_guard::{FastJsonGuard, GrammarEngine};
#[allow(unused_imports)]
pub use raw_turn_cache::{
    assistant_turn_key, canonical_assistant_turn_key,
    canonicalize_assistant_turn, canonicalize_tool_arguments, RawTurnCache, RawTurnEntry,
    RawTurnKey, RAW_TURN_CACHE_MAX_ENTRIES, RAW_TURN_CACHE_MAX_ENTRY_BYTES,
};
#[allow(unused_imports)]
pub use stream::{MuseStreamParser, StreamDelta, StreamRecipient};
#[allow(unused_imports)]
pub use template::{render_muse_chat_chunks_with_replay, PromptPart};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_parser;
#[cfg(test)]
mod tests_template;
