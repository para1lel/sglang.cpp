# DeepSeek target router

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| FFN | Select the router from the expert count and live rank width. | [Dispatch](../src/ffn/forward.cu#L572-L588)<!-- prefix: "void launch_" --> |
| Narrow target router | Write six expert IDs and six FP32 weights per live row. | [Launch](../src/ffn/small_target_gate.cu#L437-L468)<!-- prefix: "switch (rows" --> |

## Runtime path

At six live rows, the 384-expert target router stages BF16 projection tiles and selects experts in parallel. The selector applies the text or image bias before ranking experts. It normalizes the selected FP32 weights before expert dispatch. [Selection](../src/ffn/small_target_gate.cu#L373-L425)<!-- prefix: "__global__ v" -->

## Constraints and failure behavior

The staged projection and parallel selector require exactly six live rows on the rank. Other widths and the draft model follow their configured router dispatch. The FFN reports launch errors through its CUDA error handler. [Dispatch and error handling](../src/ffn/forward.cu#L575-L588)<!-- prefix: "if (weights." -->

## Verification

Use identical inputs to compare expert IDs and FP32 route weights for text and image rows. Exercise eager and retained decode with six live rows. For service timing, compare waves with the same rank widths and accepted counts. [Native serving procedure](../../../docs/deepseek-v41-agentx.md#start-the-native-arm)
