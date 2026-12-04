# DeepSeek target router

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| FFN | Select the router from the expert count and live rank width. | [Dispatch](../src/ffn/forward.cu#L572-L589)<!-- prefix: "void launch_" --> |
| Narrow target router | Write six expert IDs and six FP32 weights per live row. | [Launch](../src/ffn/small_target_gate.cu#L437-L468)<!-- prefix: "switch (rows" --> |
| Ordinary target router | Project BF16 activations and rank six experts per live row across four warps. | [Selection](../src/ffn/mega_gate.cu#L391)<!-- prefix: "__global__ _" --> |

## Runtime path

At six live rows, the 384-expert target router stages BF16 projection tiles and selects experts in parallel. The selector applies the text or image bias before ranking experts. It normalizes the selected FP32 weights before expert dispatch. [Selection](../src/ffn/small_target_gate.cu#L373-L425)<!-- prefix: "__global__ v" -->

For 48–96 live rows and eight projection splits, the 384-expert router overlaps tile loads with BF16 projection. Four warps rank the experts for each row. The selector applies text or image bias for ranking, breaks ties by lower expert ID, and normalizes the unbiased weights in FP32. [Launch](../src/ffn/mega_gate.cu#L485)<!-- prefix: "void launch_" -->

## Constraints and failure behavior

Dispatch uses the actual rank width. Target ranks with up to 16 live rows use the narrow router. Target ranks outside the narrow and ordinary specializations, and the 128-expert draft router, use the single-warp selector. The ordinary path uses the existing rank-local FP32 score workspace and writes six int32 IDs and six FP32 weights per live row. Score projection, selection, and route consumption run on the owning rank stream. [FFN dispatch](../src/ffn/forward.cu#L572-L589)<!-- prefix: "void launch_" --> · [Ordinary dispatch](../src/ffn/mega_gate.cu#L485)<!-- prefix: "void launch_" -->

## Verification

Compare expert IDs and FP32 route weights on identical inputs with text and image bias, tied experts, and padded rows. Exercise eager and retained decode with six live rows. At ordinary widths, compare the full 40-layer router on the same per-rank geometry and check public output separately. [Native serving procedure](../../../docs/deepseek-v41-agentx.md#start-the-native-arm)
