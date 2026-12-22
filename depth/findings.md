# Training fewer recipient blocks improved recall at the same midpoint

The direct replication gave 50.225% with Qwen answering and 42.400% with SmolLM2 answering. Restricting training to the final quarter while keeping the midpoint bridge unchanged gave 60.500% and 62.125%. The gains were positive on all four assignments in both directions. Native accuracy was at least 99.95% for all four midpoint conditions. These are paired observations on the same keys with two independent assignment seeds.

For the fixed-quarter comparison, all four cuts shared identical trained tensors within each direction and assignment, verified by SHA-256. Only the bridge and the split between the source and recipient computations changed. Embedding-only transfer was strongest in both directions. A midpoint handoff is the more informative demonstration of contextual interoperability because the source has already processed the entire prompt through half its blocks. The results do not isolate a universal best layer.

In an exploratory check at the 25% cut into Qwen, fitting only on password prompts raised recall from 0.7% to 54.2% over the first two assignments. Added calibration specificity came at a cost. Prose loss rose from 6.12 to 10.50 nats per token. Double precision alone left recall at 0.7%. The low score at that depth therefore depends on which examples determine the map.

[Full tables](results.md) · [Paired checks](checks.json) · [Procedure](protocol.md) · [Code](study.py)
