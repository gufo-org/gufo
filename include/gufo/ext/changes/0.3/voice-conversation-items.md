# Voice conversation items

Voice conversations (`src/ext/asr.hpp`):
- `VoiceConversation::AddItem()` takes one `Item`: a user message, a system
  message or a continuous tool result, with its ID, role, call ID and text and
  picture parts in the client's order. It is the only place to refuse an item.
  The default joins the text and forwards it to `AddUserText` or
  `AddToolOutput`. Turn-based tool results still use `AddToolOutputs`.
- `VoiceConversation::ItemFeatures` and `item_features()` declare `images`,
  `system_messages` and `consumed`. All are false by default.
- `ItemPart::image` holds an encoded PNG, JPEG or WebP file and
  `ItemPart::detail` an `ImageDetail`: `kAuto`, `kLow` or `kHigh`.
- With `system_messages`, a `role: "system"` item reaches `AddItem` and no
  longer changes `Settings::instructions`.
- `VoiceConversation::TakeConsumedItems()` returns the IDs of accepted items
  that are in the context as a whole, each once, also after a silent step.
- `Interrupt` and `ClearAudio` keep accepted items.

Existing conversations keep compiling and behave as before. They must be
rebuilt against the new header. See docs/server/audio.md for client events.
