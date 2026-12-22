# Larger consolidation replay

The previous reviewer proposed one of the five large, nonadjacent reference groups in the [original benchmark](../large_nonadjacent/README.md). All four remaining groups stopped before optimization.

| Original miss | Why the previous candidate search failed | Updated result |
| --- | --- | --- |
| OSHA puncture and laceration hazards, six members | The old duties name sharp points, edges, splinters and burrs. The replacement names the injuries that those conditions can cause. A literal or per-span match drops the old members, including clauses that also contain unrelated design details. | Exact merge accepted. The source scope and surface hazard both have to match. |
| OSHA defective equipment, four members | Two old duties repeat the withdrawal/tagging requirement, while the others describe broken equipment or worn rope. The shorter examples fell below the member-level semantic thresholds. | The full group goes to review. |
| NPS resource impacts, five members | The old duties use separate language for material use, disposal, conservation, restoration and compensation. A common similarity threshold drops several members, and the separate damage-payment provision is a competing destination. | The full group goes to review. |
| NPS cost recovery, five members | The older provisions distribute the obligation across processing, denial, withdrawal, monitoring and termination. The new paragraph is too long for the compact-rule pass, and the similarity rules confuse responsibility for costs with fee schedules and payment mechanics. | Exact merge accepted. Each stage in the new rule has one supported old duty. |

These features use the words and section structure available in the two revisions. The regulatory explanations were used for annotation, with no preamble or answer crosswalk passed to the matcher. [OSHA final rule](https://www.govinfo.gov/content/pkg/FR-2016-11-18/html/2016-24557.htm) · [NPS final rule](https://www.govinfo.gov/content/pkg/FR-2024-12-05/html/2024-28348.htm)

## Validation

The first held-out suite added five reference merges from NASA, Education and BLM revisions. Both versions accepted three and had three incorrect decisions, all incorrect additions or removals. Two entire-section NASA merges never reached selection. The [first result file](results.json) records this initial run. [NASA published revision](https://www.govinfo.gov/content/pkg/FR-2026-12-11/html/2026-25181.htm) · [Education published revision](https://www.govinfo.gov/content/pkg/FR-2026-10-08/html/2026-20687.htm) · [BLM final rule](https://www.govinfo.gov/content/pkg/FR-2024-04-12/html/2024-06997.htm)

Reviewing those misses revealed that a complete retained-section group could have strong evidence for most members and only one distinctive phrase for one member. The final rule for this case still requires unique retained text for every old section and stronger evidence for the rest of the group. The four-section NASA commercial-information merge was accepted after that adjustment. Because this revision was inspected during the adjustment, its improvement is a development result.

The [separate confirmation fixtures](../consolidation_confirmation/) were frozen before comparing the adjusted versions. They use a separate NASA subpart and a different agency's FMCS revision. The NASA passages are distinct but share the previously seen rulemaking. Both versions proposed one of two exact groups, accepted zero and produced zero incorrect accepted links. The proposed NASA group was sent to review in both runs. [FMCS final rule](https://www.govinfo.gov/content/pkg/FR-2021-09-28/html/2021-19906.htm)

The [final report](../consolidation_confirmation/results.json) compares each incorrect accepted decision by its full source and destination IDs. Across twelve suites, incorrect accepted links fell from 77 to 56 with zero new identities. In the original set, all five groups were proposed and three were accepted. Exact merges require every source member and the correct new destination. A complete group sent to review counts as a proposal only.

The benchmarks use published passages and whole sections as specified in the data files. They measure alignment, with PDF extraction covered separately by the automated suite.
