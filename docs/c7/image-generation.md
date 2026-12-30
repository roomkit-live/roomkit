# Image Generation

`ImageProvider` (RFC §25) is the surface for an agent that draws. It is
deliberately **separate from the AI provider**, the way STT and TTS already
are: the model holding a conversation is rarely one that draws, so an agent
conversing through Anthropic draws with a Gemini, OpenAI, or xAI key. Nothing
about `AIResponse` changes — images never ride the conversational response.

```python
from roomkit_providers.image.openai import OpenAIImageConfig, OpenAIImage

images = OpenAIImage(
    OpenAIImageConfig(api_key="sk-...", model="gpt-image-2", quality="high")
)
results = await images.generate("an origami fox", size="1024x1024", n=1)

results[0].data          # "data:image/png;base64,..." — always a data URI
results[0].mime_type     # "image/png"
results[0].decoded()     # raw bytes
results[0].to_image_part()  # AIImagePart — AI input, or the next edit's reference
await images.close()
```

`generate()` returns **exactly `n` results or raises** — never fewer without
an error. A size the model cannot produce raises rather than silently becoming
another geometry.

## Providers

Install `roomkit-providers>=0.32.0` for generation and editing. The offline
`MockImageProvider` requires only RoomKit.

| Client | Module | Configuration |
|---|---|---|
| `OpenAIImage` | `roomkit_providers.image.openai` | `OpenAIImageConfig` |
| `GeminiImage` | `roomkit_providers.image.gemini` | `GeminiImageConfig` |
| `XAIImage` | `roomkit_providers.image.xai` | `XAIImageConfig` |
| `MetaImage` | `roomkit_providers.image.meta` | `MetaImageConfig` |
| `OpenRouterImage` | `roomkit_providers.image.openrouter` | `OpenRouterImageConfig` |
| `AzureImage` | `roomkit_providers.image.azure` | `AzureImageConfig` |

Each client accepts a trusted `httpx2.AsyncBaseTransport` via `transport=`.
Generation, edits and redirects pass through it. Use it to enforce a
destination policy when callers choose the endpoint. A connection failure
before sending differs from a lost response that might already be billed.
Check the attempts on `ImageGenerationError` before deciding whether to retry.
See `roomkit-examples/python/models/openai_outbound_policy.py`.

```python
from roomkit_providers.image.xai import XAIImageConfig, XAIImage

images = XAIImage(XAIImageConfig(api_key="xai-..."))  # grok-imagine-image-2.0

from roomkit_providers.image.openrouter import OpenRouterImageConfig, OpenRouterImage

images = OpenRouterImage(
    OpenRouterImageConfig(api_key="sk-or-...", model="bytedance-seed/seedream-5-0-pro")
)

from roomkit_providers.image.azure import AzureImageConfig, AzureImage

images = AzureImage(
    AzureImageConfig(
        api_key="...",
        azure_endpoint="https://myresource.openai.azure.com",
        model="my-gpt-image-deployment",
    )
)
```

## Editing

Editing is `generate()` with `reference_images`, not a second method:

```python
[original] = await images.generate("an origami fox")
[edited] = await images.generate(
    "make the paper blue",
    reference_images=[original.to_image_part()],
)
```

Each provider absorbs its vendor's split (OpenAI: multipart `images.edit`;
Gemini: same-call content; xAI: JSON `/images/edits`; OpenRouter:
`input_references` on the same request). A provider that cannot edit reports
`supports_editing == False` and **raises** on references rather than quietly
generating from the prompt alone. `XAIImage` answers per model:
`grok-imagine-image-2.0` and `-quality` edit, the base `grok-imagine-image`
does not.

## The data-URI invariant

`ImageResult.data` is always `data:<mime>;base64,<payload>` — never bare
base64, never a remote URL. `MediaContent.url` accepts data URIs, so a
generated image enters a room without conversion:

```python
from roomkit.models import MediaContent

await kit.send_event(
    room_id=room_id,
    channel_id="bot",
    content=MediaContent(url=result.data, mime_type=result.mime_type),
    addressed_to=[],  # the picture answers the turn; unaddressed, it would
                      # re-enter as a fresh prompt and the agent would draw again
)
```

The usual wiring is a tool: the `AIChannel` calls a `generate_image` tool, the
handler draws through the `ImageProvider` and posts the `MediaContent`, and
returns *text* to the model ("Drew 1 image"). See
`roomkit-examples/python/media/images/image_generation.py` for the complete runnable version.

## Usage and cost

`ImageResult.usage` carries up to four **disjoint** counters — `input_tokens`,
`input_image_tokens`, `output_tokens`, `output_image_tokens` — each token
counted exactly once; counters a vendor does not report are absent, not zero.

- OpenAI and Gemini meter per token: their catalog entries carry
  `ModelPricing` with `image_input_per_million` / `image_output_per_million`,
  and `entry.pricing.cost_for(result.usage)` prices a generation in USD.
- xAI and most of OpenRouter's lineup bill a flat amount per image: their
  catalog entries deliberately carry **no** `pricing` (a per-image charge
  restated per token would be wrong, not missing). OpenRouter reports what it
  billed on every call, surfaced as `result.usage["cost"]` (USD).

## Catalogs

`available_models()` (classmethod, offline) lists each provider's image
models, tagged `capabilities=["image_gen", "edit"]`. The image catalog is
**disjoint** from `AIProvider.available_models()` — no id draws *and*
converses. `catalog_entry()` returns the active model's `ModelInfo` or `None`.
Azure returns an empty catalog (deployments are user-named); OpenRouter's is a
curated slice — the live set is OpenRouter's public
`GET /api/v1/images/models`.

## Testing

```python
from roomkit.providers.image import MockImageProvider

images = MockImageProvider()                      # or MockImageProvider(images=[png_bytes])
[result] = await images.generate("anything")
assert result.decoded().startswith(b"\x89PNG")
assert images.calls == [("anything", None, 1, [])]

MockImageProvider(supports_editing=False)         # raises on reference_images
```
