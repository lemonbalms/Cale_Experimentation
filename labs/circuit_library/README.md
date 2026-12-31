# Circuit library · Qwen4

[Locked predictions](experiments/cale/PIVOT_ROUTEATOM.md) · [Recurring expert substitutions](experiments/cale/PIVOT_ROUTEATOM_IDENTITY.md) · [Reproduce](REPRODUCE.md#locked-predictions-and-individual-expert-substitutions). On 768 fresh sets, the preselected second-order rule found all 35 induced A errors under two Korean instructions but also called two ties A. Cutting the layer 38 projection columns of heads 2 and 3 restored 34 correct answers. Six required the joint cut. Baseline losses were zero for the Korean prompts and three for English.

[Incoming positions](experiments/cale/PIVOT_ENTRYSPLIT.md) · [Expert routing and paired columns](experiments/cale/PIVOT_ROUTESPLIT.md) · [Reproduce](REPRODUCE.md#inherited-positions-and-expert-routing). Two direct writes reproduced 38 of 86 strict winner changes in both directions. Adding the incoming state at position 63 in layer 36 yielded 74 matches. Adding position 62 instead yielded 30. In a separate task, second-order recombination after layer 38 input mixing reproduced the sets of 25 and 10 induced A errors under two Korean instructions. Zeroing the output projection columns of heads 2 and 3 at the last position restored 24 and 10 correct answers.

[Two-position boundary](experiments/cale/PIVOT_WRITEBRIDGE.md) · [Where to combine reads](experiments/cale/PIVOT_READSTAGE.md) · [Reproduce](REPRODUCE.md#complete-suffix-cuts-and-stagewise-recombination). Switching the row 61 key and value together with the lagged value at row 62 reduced score error relative to either intervention alone. Both directions reproduced the same 36 of 78 strict winner changes. In a separate experiment, silencing heads 2 and 3 at the last position in layer 38 restored correct answers on all 26 and 4 induced A errors under two Korean instructions. Subtracting their mean change alone restored 15 and 3.

[Filter inputs](experiments/cale/PIVOT_LAGFLOW.md) · [Frozen reads](experiments/cale/PIVOT_READBASIS.md) · [Reproduction](REPRODUCE.md#filter-input-exchange-and-fixed-read-directions). Exchanging the preceding input to the key and value filters at position 62 reproduced 53 of 75 full top-choice changes going forward and 59 going back. In a separate study a 1 KiB mean from 64 earlier prompts transferred the score effect of two heads across two Korean instructions. Subtracting it corrected only 5 of 9 and 1 of 8 induced A errors.

[Paired reads](experiments/cale/PIVOT_READPAIR.md) · [Choice thresholds](experiments/cale/PIVOT_READPAIR_BOUNDARY.md) · [Reproduction](REPRODUCE.md#paired-reads-and-matched-margins). Suppressing layer 38 heads 2 and 3 at the last token reversed all eleven induced A errors on Korean prompts. Adding their reads to two residual paths reproduced only six. The pair did not meet the full score criteria.

[Filter coefficients](experiments/cale/PIVOT_LAGTAP.md) · [Final reads](experiments/cale/PIVOT_READSPLIT.md) · [Reproduction](REPRODUCE.md#filter-taps-and-final-reads). Reinstalling a private 24 KiB lag-one slice restored all 94 top-choice changes. Deleting it at row 62 also damaged baseline accuracy. In a separate Korean task, suppressing layer 38 heads 0–7 at the last position reduced A errors from twelve to two. The effect failed the prespecified majority test.

[Studies 757–760](experiments/cale/PIVOT_ALPHASHIFT.md) · [State updates](experiments/cale/PIVOT_SCANWRITES.md) · [Head groups and weights](experiments/cale/PIVOT_LETTERGATE.md) · [Reproduction](REPRODUCE.md#a-errors-and-recurrent-writes). Transferring key and value changes at two positions recovered 101 of 123 top-choice changes. Matched rotations recovered nine. In a separate study, the Korean excess of losses to A did not replicate at the prespecified threshold on the second panel (3/192 sets versus 0/192). Several combinations of paths through layer 38 recovered the score shift. No proper subset reproduced the exact set of errors.

[Studies 745–748](experiments/cale/PIVOT_RELAYS.md) · [Scan paths](experiments/cale/PIVOT_SCANWAYS.md) · [Independent transfer](experiments/cale/PIVOT_PORTAGE.md) · [Reproduction](REPRODUCE.md#role-tokens-and-scan-history). A saved layer-34 direction exactly replayed the recorded scores but introduced 15 errors on 576 Korean prompts. Position 60 carried most of its effect. In a separate intervention, earlier recurrent updates recovered the second newline's effect with R of 0.819–0.950.

[Studies 738–744](experiments/cale/PIVOT_INITIALS.md) · [Aggregate tables](experiments/cale/PIVOT_INITIALS_TABLES.md) · [Reproduction](REPRODUCE.md#swapping-an-instruction-and-reusing-a-direction). Changing `uppercase` to `capital` removed 61 absent-U choices across new and archived prompts. Of these, 56 became correct. Both wordings preserved all 117 correct U answers. Jointly swapping positions 59 and 60 at layer 34 reproduced much of the U−C score shift in the affected context. A fixed mean extracted at two newline positions failed to transfer across contexts.

[Studies 732–737](experiments/cale/PIVOT_LAST_READS.md) · [Counts](experiments/cale/PIVOT_LAST_READS_TABLES.md) · [Reproduction](REPRODUCE.md#routing-the-last-query-across-six-layers). Direct reads from the second newline reduced squared margin error by 89.7–97.4%. When selecting layers to read both changed positions, the minimal passing sets were {36, 38} and {34, 35, 38}. Layer 38 alone passed one of eight comparisons.

[Studies 726–731](experiments/cale/PIVOT_SLUICE.md) · [Counts](experiments/cale/PIVOT_SLUICE_TABLES.md) · [Reproduction](REPRODUCE.md#isolating-a-single-assistant-token-read). Transferring both key and value at position 58 reduced squared error at layer 35 head 7 on the assistant token by 99.92–99.95%. That read alone reproduced 0/13 reciprocal switches. Recombining it with the complementary path reproduced both winners for all 13 pairs across 12 independent sets.

[Studies 720–725](experiments/cale/PIVOT_FUNNEL.md) · [Outcome counts](experiments/cale/PIVOT_FUNNEL_TABLES.md) · [Reproduction](REPRODUCE.md#matched-attention-transfers-and-additive-replay). Layer 35 head 7 at the assistant token shifted margins in both contexts. Its isolated transfer reproduced none of eight reciprocal switches. Recombining the full head and complementary paths at layer 35 reproduced both unique winners on all eight pairs from six independent sets.

[Studies 713–719](experiments/cale/PIVOT_CROSSROADS.md) · [Reproduce](REPRODUCE.md#head-complements-and-parameter-dependence). Clamping the final attention output at layer 38 eliminated all 11 original paired reversals. Clamping the MLP output retained all 11. Adding the two isolated layer 35 effects predicted the ordering of two fixed candidates in both directions for 8 of 10 exact exchanges. Full-vocabulary prediction and permanent storage remain open.

[Studies 710–712](experiments/cale/PIVOT_TRANSIT.md) · [Reproduce](REPRODUCE.md#two-serial-cuts-at-layers-35-and-38). On 192 fresh sets, transferring heads 0–7 at the five positions before the final token in layer 35, then the final state after layer 38, moved both letter margins in both contexts. This restricted route reproduced none of the 16 paired reversals from the layer 34 newline swap. The swap beat the neighboring marker control in only one of four comparisons.

[Studies 706–709](experiments/cale/PIVOT_NEIGHBOR.md) · [Reproduce](REPRODUCE.md#paired-decisions-and-inward-competitors). Swapping two newline states at layer 34 changed the target’s margin over both the adjacent and opposite letters. Intervening on heads 0–7 across positions at layer 35 or on the final token after layer 38 separately met the transfer and closure criteria in both contexts. Only 4 of 66 asymmetric pairs exchanged their decisions. No cut met the statistical test for that outcome.

[Studies 702–705](experiments/cale/PIVOT_WAYPOINT.md) · [Reproduce](REPRODUCE.md#paired-residual-transfers-through-head-seven). Across 192 fresh sets, transferring two newline states at layer 24 changed an endpoint contrast in layer 35 head 7. Clamping and restoring their keys and values passed in all 16 pooled conditions. Neither original runner-up met the baseline criterion in any condition. In a post hoc comparison, swapping the two states at layer 34 reversed both decisions in 20 of 65 pairs with one correct response. Restricting the transfer to head 7 gave 0 of 65.

[Studies 698–701](experiments/cale/PIVOT_DICTION.md) · [Reproduce](REPRODUCE.md#reciprocal-single-token-transfers). Exchanging and restoring keys and values at two newlines in layer 35, head 7 reversed and recovered the `list` versus `sequence` effect on relative site contributions. The opposite-endpoint test passed 16/16 pooled comparisons and 30/32 by placement. Against the original runner-up, the baseline effect passed 0/16.

[Studies 694–697](experiments/cale/PIVOT_PHRASING.md) · [Reproduce](REPRODUCE.md#reciprocal-wording-interventions). Changing only `list` to `sequence` reversed the average ordering of two newline contributions in layer 35 head 7. The shift toward position 61 over 58 passed all eight comparisons for each question. Among 67 strict wins lost to QKV swaps in unequal-end lists, returning the original question-by-order interaction alone rescued 59. Returning both newline values rescued 44. The target still outscored the other endpoint in 52 losses.

[Studies 688–693](experiments/cale/PIVOT_GRAFT.md) · [Reproduce](REPRODUCE.md#cross-list-letter-transfer). Transplanting the question-by-order interaction of layer 35 head 7 from lists with different middle letters restored all 12 strict wins lost to sign reversal. The full path including matched controls passed 13/16 conditions per unequal-end panel. Signals from absent letters shifted the corresponding scores in 16/16 conditions per panel. Only one of 3,072 prompts acquired an absent letter as the new unique winner.

[Studies 673–687](experiments/cale/PIVOT_CONCORD.md) · [Direct interventions](experiments/cale/PIVOT_PARITY.md) · [Reproduce](REPRODUCE.md#paired-head-interventions). In layer 35 head 7, the interaction of question and endpoint order recovered both letters in 384/384 four-prompt sets per unequal-end panel on fresh lists. Reversing it cost nine strict wins. The opposite endpoint won none of those nine. Transferring the interaction from another wording restored eight. The full test including displacement controls passed in 14/16 and 15/16 conditions.

[Studies 664–672](experiments/cale/PIVOT_NEWLINE.md) · [Weight edits](experiments/cale/PIVOT_ALPHABET.md) · [Reproduce](REPRODUCE.md#joint-newline-interventions). On 192 new lists, restoring the value at position 61 alone rescued the same 12 answers as restoring both late newlines in layer 35 head 7. Removing 25 uppercase readout directions reduced the mean two-site interaction by 93–95% across the unequal-end panels. The native target–rival gap fell by less than 1% in each. Neither panel passed every predeclared condition.

[Studies 658–663](experiments/cale/PIVOT_LITTORAL.md) · [Reproduce](REPRODUCE.md#nested-token-interventions). For first versus last letters, 34 key/value sites in layer 35 head 7 passed all 16 conditions in each unequal-endpoint panel. The eight boundary sites passed 12 and 15. Two newline positions emerged in a post hoc screen. Studies 664–669 tested their joint effect on new lists.

[Studies 653–657](experiments/cale/PIVOT_STRAIT.md) · [Reproduce](REPRODUCE.md#token-level-key-and-value-replay). Swapping keys reversed the query–value interaction at layer 35 head 7 in all 16 conditions of each unequal-end panel and none of the equal-end controls. The endpoint positions failed the insertion and restoration test.

[Studies 648–652](experiments/cale/PIVOT_FJORD.md) · [Reproduce](REPRODUCE.md#four-factor-attention-replay). Replaying all four components of head 7 at layer 35 reduced the target gap by 1.931 logits and cleared controls in 16/16 primary conditions. Query and value each passed 14/16. The key-dependent reversal of their interaction is exploratory.

[Studies 643–647](experiments/cale/PIVOT_ESTUARY.md) · [Reproduce](REPRODUCE.md#centered-head-transfer). With all four interior letters replaced, centered transfer at layer 35 head 7 gave +1.939 logits for matching endpoints and −1.965 for reversed endpoints. Both unequal-endpoint panels passed in 16/16 cells. Adding cross-stream rotations reduced these counts to 6/16 and 4/16.

[Studies 638–642](experiments/cale/PIVOT_TRIBUTARY.md) · [Reproduce](REPRODUCE.md#layer-35-head-groups-and-projection-weights). Selecting layer 35 head 7 on separate lists and exchanging its input to the output projection reduced the target gap by 1.949 logits on average. Transfer and reversal cleared the matched competitor in all 16 primary conditions. Weight dependence passed in none.

[Studies 632–637](experiments/cale/PIVOT_CROSSFLOW.md) · [Reproduce](REPRODUCE.md#value-gain-and-head-transport). With B at one end, exchanging only the layer 35 output vector changed the mean target gap by −1.690 logits. Exchanging only its four gains changed it by −0.019. Vector dominance passed 28 of 32 cells. Only 2 of 32 cleared all six rotation controls.

[Studies 628–631](experiments/cale/PIVOT_CHICORY.md) · [Reproduce](REPRODUCE.md#isolating-a-layer-36-mediator). With B at one end, swapping layer 35 attention reduced the mean target gap by 1.771 logits after recomputing layers 36–39. Restoring only head 22 at layer 36 left a 1.754-logit reduction. Mediation passed in 0 of 16 conditions under each readout.

[Studies 625–627](experiments/cale/PIVOT_SENNA.md) · [Reproduce](REPRODUCE.md#early-writer-interventions). Among 73 writes, layer 35 attention ranked first. Its isolated exchange reduced the gap by 0.216 logits across eight held-out single-B cells, with strict hits unchanged at 762/768. The previous head 22 near miss passed in two new blocks. A direct connection between these sites remains untested.

[Studies 621–624](experiments/cale/PIVOT_ROOIBOS.md) · [Reproduce](REPRODUCE.md#layer-36-head-and-carry-tests). On single-B lists the layer 35 output accounted for about 70% of the layer 36 gap effect. Restoring final streams 1 and 4 recovered 61 of 63 lost wins after the layer 37 swap. Layer 36 head 22 passed the projection-weight tests but missed one of 32 cells in the isolated final-stream test.

[Studies 617–620](experiments/cale/PIVOT_TULSI.md) · [Reproduce](REPRODUCE.md#serial-carry-and-weight-restoration). On single-B lists the layer 36 output affected the endpoint gap through one layer 38 residual direction and final streams 1 and 4. None of three layer 37 weight banks passed across contexts. Restoring both streams recovered all 20 lost wins, but panel two had only nine losses, below the required ten.

[Studies 613–616](experiments/cale/PIVOT_HYSSOP.md) · [Reproduce](REPRODUCE.md#joint-products-and-original-operands). Restoring streams 1 and 4 recovered 41 of 47 lost strict wins on single-B lists, versus 2 for streams 2 and 3. Separately, the layer 37 carry accounted for a majority of the direct projected gap effect. A serial test of both sites remains open.

[Studies 609–612](experiments/cale/PIVOT_LOVAGE.md) · [Reproduce](REPRODUCE.md#frozen-runner-and-final-mixer). A layer 38 residual edit narrowed the endpoint gap through streams 1 and 4. On single-B lists all 44 lost strict wins had B leading by at most two logits. After excluding ties, the original runner-up won 31 of 33 times.

[Studies 605–608](experiments/cale/PIVOT_CLARY.md) · [Reproduce](REPRODUCE.md#four-residual-writes). With B at just one endpoint and the channel 140 product held fixed, a residual edit reduced the mean answer gap by 2.392 logits. Restoring only the direct layer 38 residual recovered 1.797 logits. Both contrasts passed matched controls in all 16 cells.

[Studies 601–604](experiments/cale/PIVOT_MACE.md) tested one residual direction through a fully recomputed model tail. On lists with B at just one end, changing only up 140 widened the target gap by 1.091 logits on average. Holding channel 140 fixed while changing other paths narrowed it by 2.405 logits. Both contrasts passed in all 16 cells. The total effect passed in 12. [Reproduction](REPRODUCE.md#live-residual-test).

[Studies 597–600](experiments/cale/PIVOT_CRESS.md) isolated a single residual direction on lists with B at just one end. It reproduced 99.2% of the mean score gap shift through shared up row 140. Holding it back removed 97.0%. Blind swaps failed the accuracy test across 4,608 prompts. [Reproduction](REPRODUCE.md#residual-direction).

[Studies 593–596](experiments/cale/PIVOT_CASSIA.md) · [Reproduce](REPRODUCE.md#native-up-transfer). In first-versus-last queries, the layer 38 residual affected the paired candidate gap through shared up row 140 at layer 39. Isolating that write and holding it back both passed. The effect did not replicate across the middle-position tasks. No accuracy gain passed the registered tests.

[Studies 589–592](experiments/cale/PIVOT_CARAWAY.md) · [Reproduce](REPRODUCE.md#shared-reader-transfer). A single up row of shared channel 140 at layer 39 with a previously calibrated threshold classified 4,587 of 4,608 B versus other targets. A standalone 4,240-byte readout reproduced every classification from host states. Positive B score effects did not replicate across both instructions. No accuracy gain was established.

[Studies 585–588](experiments/cale/PIVOT_CHERVIL.md) · [Reproduction](REPRODUCE.md#shared-channel-responses). A frozen 8,360-byte reader of the layer 39 shared input distinguished B from non-B targets on 3,072/3,072 new prompts. Joint B-logit sign prediction missed the per-slice criterion. Exchanging both pre-product baselines reversed modulation at both D placements.

[Studies 581–584](experiments/cale/PIVOT_CAPER.md) · [Reproduction](REPRODUCE.md#shared-context-paths). The layer 38 post-attention residual carried most of the projected change on D-requesting BD and DB prompts. Swapping both factors of two shared channels reversed the B-logit contrast. Strict accuracy gains remain unconfirmed.

[Studies 577–580](experiments/cale/PIVOT_DILL.md) · [Reproduction](REPRODUCE.md#shared-direction-library). Orientation reversed B-logit modulation at both fixed lengths on D-requesting BD and DB prompts. Two frozen four-number codes transferred to new stems in the same checkpoint. Their effects depended on the receiving context. Adding either to the original input left strict correctness unchanged.

[Studies 573–576](experiments/cale/PIVOT_ANISE.md) · [Reproduction](REPRODUCE.md#shared-input-coordinates). On D answers, four incoming directions reproduced 86.7–94.7% of the B-logit drop through the shared expert. Swapping the donor question reversed the mean sign on BD and DB. Strict accuracy gains remain unconfirmed.

[Studies 569–572](experiments/cale/PIVOT_SUMAC.md) · [Reproduction](REPRODUCE.md#shared-channel-roles). Both channels lower the B logit when the requested endpoint is D. Channel 140 also lowers it when B is correct. Deleting either or both output columns left strict correctness unchanged on 4,608 inputs.

[Studies 565–568](experiments/cale/PIVOT_FENNEL.md) · [Reproduction](REPRODUCE.md#shared-channel-replay). On D-last prompts, switching shared channels 223 and 140 reproduced 96.8–101.2% of the B-logit suppression along the layer 39 shared path. Reloading just their two output columns recovered all vocabulary scores in 9,216 states. Deletion did not change the winning answers.

[Studies 561–564](experiments/cale/PIVOT_CUMIN.md) · [Reproduction](REPRODUCE.md#shared-expert-crossings). When D was correct, restoring the B/D direction in layer 38 head 5 changed the shared expert output at layer 39. Switching this output alone increased the D over B logit gap by 0.264–0.324, largely by lowering B. The winning token stayed the same in these B/D crossings. Neither individual channel was established as necessary.

[Studies 557–560](experiments/cale/PIVOT_CLOVE.md) · [Reproduction](REPRODUCE.md#conditional-head-paths). On mixed-case B/D endings a direction within layer 38 head 5 improved the logit gap while its complement partially offset the gain. The offset persisted with the final MLP frozen. Deleting layer 36 head 22 attenuated the paired P projection by 7.67–8.99% with no loss of strict winners.

[Studies 553–556](experiments/cale/PIVOT_MINT.md) · [Reproduction](REPRODUCE.md#head-weight-interventions). Removing a prespecified direction in layer 38 head 5 lowered the B/D last-letter logit gap by 0.99–1.61. Adding just that component to the deleted block raised the gap by 1.01–1.64. The same 765 of 768 prompts had a strict correct winner before and after directional removal.

[Studies 549–552](experiments/cale/PIVOT_BASIL.md) · [Reproduction](REPRODUCE.md#matched-path-controls). All 352 control geometries passed. Clamping layer 38 preserved the earlier projected score effect. Transplanting the paired signals from five exchanged sites raised strict A wins from 23/192 to 123/192. Live downstream computation without the paired transplant yielded 0/192.

[Studies 545–548](experiments/cale/PIVOT_THYME.md) · [Local replay](REPRODUCE.md#live-paired-writes). Attention writes at layers 36 and 38 affected pair scores through distinct transferred signals. Changing the layer 39 MLP write after transfer raised strict A wins from 31/192 to 165/192 in the C-ending report Answer condition. Simultaneous interventions failed the matched-dose requirement.

[Studies 541–544](experiments/cale/PIVOT_SORREL.md) · [Local replay](REPRODUCE.md#crossed-wording-sources). Changing only the source wording of two paired signals raised strict A wins from 34/192 to 122/192 on C-ending prompts. Each source shifted the pair score in both panels and directions. With both signals fixed, no sustained positive host effect survived. Removing the unique stream 0/2 output direction also changed 873 native winners.

[Studies 537–540](experiments/cale/PIVOT_WALNUT.md) · [Local replay](REPRODUCE.md#conditional-residual-exchanges). Adding stream 3 to the 02 projection raised strict C-to-A four-way matches from 7 to 462 of 768. Score changes replicated in both directions. In the report / Answer wording only 15 of 96 skip-only prompts in each panel chose A. Removing the predicted stream 3 component of the output rows also changed one unshifted top token.

[Studies 533–536](experiments/cale/PIVOT_PECAN.md) · [Local replay](REPRODUCE.md#residual-transfer-and-output-rows). With final attention fixed, an exchange of streams 0, 2 and 3 produced strict residual-following answers in all four configurations on 2,812 of 3,072 last-letter prompts. Removing one calibrated direction from the exchange left zero four-way matches. That direction alone transferred both ways for B/D, with only 6 of 768 matches for C to A. Editing the predicted vocabulary reader also changed 831 unshifted choices.

[Studies 529–532](experiments/cale/PIVOT_QUINCE.md) · [Local replay](REPRODUCE.md#native-decision-paths). Under fixed attention, exchanging the residual and MLP write left zero correct last-letter choices. Restoring only the residual rescued 3,000 of 3,072 inputs, and restoring only the write rescued 41. The near-margin subset was too small for inference.

[Studies 525–528](experiments/cale/PIVOT_COCOA.md) · [Local replay](REPRODUCE.md#within-stream-alignment). A dot term in stream 3 mediated part of the cue effect at layer 39, channel 129. Omitting it left last-cue top tokens unchanged. A 6 KiB source projection passed the total score-change criteria with both scalar inputs supplied. All tested formats missed some intermediate changes.

[Studies 521–524](experiments/cale/PIVOT_GUAVA.md) · [Local replay](REPRODUCE.md#four-inverse-rms-paths). At fixed channel 129 inputs on lists ending in C, introducing and withholding stream 3 normalization reproduced a cue-context effect across all eight cells. A separate intervention implicated the pooled dot term. With a cached FP64 source projection, the full pair-score forecast met both panel criteria in 64 conditions and 96 paired differences.

[Studies 517–520](experiments/cale/PIVOT_PEACH.md) · [Local replay](REPRODUCE.md#mixer-paths). With the same two channel 129 values from a last-letter cue, the direct inverse RMS path attenuated the C−A response more in the last-letter context than in the first-letter context on lists ending in C. This held across both panels and four wordings with the original and edited columns. The context contrast for the total response fell short of the replication rule.

[Studies 513–516](experiments/cale/PIVOT_MANGO.md) · [Local replay](REPRODUCE.md#readout-precision). On held-out last-letter prompts after removal of channel 116’s raw vocabulary component, upgrading only the vocabulary read reduced relative error under a fixed final mixer from 22.55–31.31% to 2.49–3.55%. Rounding separate predicted scores reduced error on the unchanged BF16 path to 11.52–19.92%. That forecast missed the threshold for channel 129.

[Studies 509–512](experiments/cale/PIVOT_KIWI.md) · [Local replay](REPRODUCE.md#readout-transport). Removing the raw D−B component of shared channel 116 left about 47% of its paired response. Correcting the direction for the learned final normalization weights before removal brought that response close to zero with a small sign reversal. The difference replicated across both endings, four wordings and two panels. Relative prediction error on individual prompts was 22.46–29.30%, above the prespecified 20% limit.

[Studies 505–508](experiments/cale/PIVOT_PEAR.md) · [Local replay](REPRODUCE.md#bounded-channel-replay). Restoring one channel shifted the score toward the requested ending. Subtracting just the interaction favored C or D on both endings. Channel 116 retained a B versus D response after its raw decoder direction was removed, even with the final mixer factors held fixed.

[Studies 501–504](experiments/cale/PIVOT_LIME.md) · [Local replay](REPRODUCE.md#two-origin-deletions). Removing a SiLU interaction at layer 39 channel 129 or a cross term at 116 shifted pair scores toward C or D respectively, even on the opposite ending. Deletion also raised the original C or D margin. Neither term passed the test for a necessary positive contribution in both directions.

[Studies 497–500](experiments/cale/PIVOT_PLUM.md) · [Local replay](REPRODUCE.md#four-stream-factorial). We tested all 16 input subsets and intervened at 11 boundaries in layer 39. With the original competitor fixed, the seven C channels showed a large score change after the expert SiLU. The A channel and seven D channels showed a large change after multiplication. The joint effect minus the sum of single effects did not meet the full replication rule under this fixed comparison.

[Studies 493–496](experiments/cale/PIVOT_OLIVE.md) · [Local replay](REPRODUCE.md#restoring-two-shared-modules). Reinserting either eight-channel unit at its original product positions reproduced every logit on all 6,144 held-out prompts. Adding two separately projected BF16 outputs preserved the top token yet matched no complete logit vector. We distinguish letter-pair effects, margins against the vocabulary and the role of four input streams.

[Studies 489–492](experiments/cale/PIVOT_TEAK.md) · [Local replay](REPRODUCE.md#shared-product-and-column-exchanges). Restoring eight layer 39 shared channels increased the A and C margins across both new panels. The same intervention did not replicate for B or D. A separate process reproduced the masked contribution on 1,536 real feature vectors when the eight channels occupied their original column positions. The preceding model still supplied the inputs.

[Studies 485–488](experiments/cale/PIVOT_PALM.md) · [Local replay](REPRODUCE.md#expert-contributions-and-output-weights). On 192 held-out lists, the layer 39 shared expert contributed about 70% of the MLP margin gain toward A and 97% toward C under order averaging. Removing the A–C component from eight routed output matrices reduced transfer. The starting margin rose more than the final margin. Weight edits did not reliably reduce strict wins. First-letter probes exceeded the movement error threshold.

[Studies 481–484](experiments/cale/PIVOT_YEW.md) · [Local replay](REPRODUCE.md#held-out-additive-readout). In three fresh panels of 96 lists, one projection transferred through both the layer 39 direct sum and MLP passed the bidirectional strict-win and margin controls for A and C. Of 1,125 recoveries missed by each path alone, 1,109 were also predicted by adding their per-token logit changes. A fixed signed displacement passed the strict-win criterion for C only.

[Studies 477–480](experiments/cale/PIVOT_PINE.md) · [Local replay](REPRODUCE.md#reciprocal-residual-interventions). On two reused panels, restoring one projection to both the layer 39 residual sum and MLP after an actual final-letter change recovered 348/379 and 360/381 C wins, versus 216/366 and 212/377 A wins. Insertion and removal cleared the controls for strict wins and margins in all four wordings. The coefficient requires both states. Fresh replication remains open.

[Studies 473–476](experiments/cale/PIVOT_FIR.md) · [Local replay](REPRODUCE.md#pre-product-crossings-and-live-repairs). Channel 82’s response switched sign with its starting operands. Restoring the complete direct input to the layer 39 residual sum and MLP recovered 83/83 and 87/87 lost last-letter wins across four wordings of two new 96-stem panels. Correct margins cleared the controls. Win counts did not clear them in every wording. One previous-panel error persisted. The minimal sufficient signal is still unknown.

[Studies 469–472](experiments/cale/PIVOT_BEECH.md) · [Local replay](REPRODUCE.md#matched-changes-across-question-cues). Under a fixed +36 perturbation, transferring product changes in channels 58 and 82 between first and last questions transferred the sign of sensitivity to a frozen C-row edit. The donor contrast was 0.773 and 0.780 logits in two independent groups of 96 stems. The unedited model showed no consistent gain in strict wins after restoring these two products.

[Studies 465–468](experiments/cale/PIVOT_JUNIPER.md) · [Local reproduction](REPRODUCE.md#product-channels-and-paired-transpositions). After screening 512 products on 96 stems, moving channels 58 and 82 together on 96 new C-ending stems increased sensitivity to the C-row edit by 0.486 logits on first questions and decreased it by 0.295 on last questions. The pair passed insertion, removal and rotation controls for the +36 intervention. Neither single channel passed both questions. Paired A/C exchange replicated the last effect only. This finding concerns an edited decoder under a particular intervention.

[Studies 461–464](experiments/cale/PIVOT_LARCH.md) · [Direct and attention inputs](experiments/cale/pivot-larch.html). On first-letter questions with a fixed +36 perturbation, the additional sensitivity to the C-row edit was 1.285 logits through the direct residual alone, 0.088 through attention alone and 1.400 together at the native output residual. The MLP vector dominated its injection gain. This pattern repeated with changed starts and a separate D-ending panel. Three of 4,569 original wins were lost under the full edit. The penultimate letter competed with C on all three. This last observation is exploratory.

[Studies 457–460](experiments/cale/PIVOT_ALDER.md) · [Five-signal explorer](experiments/cale/pivot-alder.html). On 960 new stems, streams 0 and 3 recovered 584 of 774 induced C-to-A errors. Streams 1 and 2 recovered none. With layer 39 recomputed, a fixed C-row intervention left 242 of 657 recoveries intact. Each perpendicular control retained 640. All 20 primary transition comparisons passed. On the 96-stem pathway panel, a fixed displacement exposed an additional effect on first-letter questions, carried mainly by the layer 39 MLP output even with the 404 product clamped. The intermediate connection is unresolved.

[Studies 453–456](experiments/cale/PIVOT_OAK.md) · [Per-item explorer](experiments/cale/pivot-oak.html). A fixed, reversible C readout edit calibrated on 449 preserved all 4,590 original wins across 4,608 new trials. It reduced the C−A response to channel 404 from +1.700 to +0.306 logits after the paired perturbation on ordinary C endings. Streams 0 and 3 recovered 60 of 88 strict A errors, versus zero for 1 and 2. The score advantage replicated across four wordings. The recovery-count test passed in only one. A fixed input shift also exposed C suppression on first-item questions even with the channel clamped.

[Studies 449–452](experiments/cale/PIVOT_ASPEN.md) · [Interactive comparison](experiments/cale/pivot-aspen.html). After an A signal was transferred to lists ending in C, allowing shared channel 404 to respond increased the C logit by 1.782 and A by 0.151 on 96 fresh backgrounds across four wordings. With layer 39 writes frozen, reopening streams 0 and 3 together restored 50 of 68 strict A errors to C in a post hoc comparison. Streams 1 and 2 restored none. Removing the channel direction from the C output row left only 204 of 373 original C wins intact, failing the 95% retention requirement.

[Studies 445–448](experiments/cale/PIVOT_MAPLE.md) · [Interactive comparison](experiments/cale/pivot-maple.html). In 96 fresh backgrounds, the sign of channel 404 decoded the final A or C in 767/768 trials. Flipping it left every original correct answer intact. After a residual swap, driving the channel negative increased C relative to A for either ending. Restoring only the direct residual rescued 62 of 83 C-to-A reversals. The matched-margin experiment used the full vocabulary. Which output row carries the effect remains open.

[Studies 440–444](experiments/cale/PIVOT_WILLOW.md) · [Interactive comparison](experiments/cale/pivot-willow.html). On 96 new backgrounds the sign of shared MLP38 channel 404’s up projection identified the final A or C in 765 of 768 prompts. A post hoc check found 329 of 376 initially correct C answers survived a sign reversal under a residual swap. Restoring just this channel’s response to a held shared vector recovered C on 74 of 100 A reversals. The study separates two input rows and two layer 39 contributions. The causal role of sign alone remains open.

[Shared channel 404 and its output column (436–439)](experiments/cale/PIVOT_HAZEL.md) · [Explore the interventions](experiments/cale/pivot-hazel.html). Screening all 512 shared MLP38 channels on 433 selected channel 404. On 96 fresh backgrounds, with the natural swap and layer 39 live, restoring only its response rescued 82 of 119 C-to-A flips under a shared-vector clamp. The same intervention rescued 67 of 91 with B/D leading and 0 of 361 D-to-B flips. Score effects replicated more consistently than changes of winner. The result concerns a conditional response at the final token.

[Studies 433–435](experiments/cale/PIVOT_GROVE.md) · [Explore all 16 combinations](experiments/cale/pivot-grove.html) · [Reproduce](REPRODUCE.md#crossed-mlp38-components)

On fresh A/C lists starting outside A–D, freezing only the layer 38 shared expert after an axis swap left 102 C answers switched to A. Reopening it restored 87 of those answers with layer 39 live. Recovery of the C versus A score gap passed both sets of rotation controls and the first-letter control in all four wordings. Suppression of actual switches passed in three.

[Studies 430–432](experiments/cale/PIVOT_ELM.md) · [Explore the eight paths](experiments/cale/pivot-elm.html) · [Reproduce](REPRODUCE.md#matched-contexts-and-directional-path-effects)

With layer 39 live, holding the layer 38 MLP contribution at its original value let an axis swap switch 150 C answers to A on lists starting outside A–D. Recomputing that contribution returned 134 of the same prompts to C. Equal-distance edits also affected A/C scores on the first-letter control. The frozen B/D readout restored 576 of 581 live switches and all 602 clamped switches on new lists.

[Studies 426–429](experiments/cale/PIVOT_FLINT.md) · [Explore stability and interference](experiments/cale/pivot-flint.html) · [Reproduce](REPRODUCE.md#per-item-protection-and-joint-readout)

On new B/D lists, a fixed two-row edit retained all 764 initially correct last-letter choices and kept 744 of 768 original score gaps within one logit. It reversed 572 of 576 switches with later computations active and 576 of 576 with their contributions held fixed. Neither J/E nor A/C met the same criteria in all eight conditions. Applying all three edits together changed some winners on both of those tasks.

[Studies 423–425](experiments/cale/PIVOT_LYRA.md) · [Explore matched movements](experiments/cale/pivot-lyra.html) · [Reproduce](REPRODUCE.md#protected-readout-and-matched-positions)

In the single-endpoint comparison, changing a layer 38 signal switched 557 last-letter answers and 116 first-letter answers. Using the last-letter movement size for both produced 557 and 550 switches. On the last-letter task, one fixed edit to the B and D output rows reversed all 557 switches while keeping all 759 originally correct choices. Only 280 of 768 original score gaps stayed within one logit.

[Studies 421–422](experiments/cale/PIVOT_PARALLAX.md) · [Inspect individual items](experiments/cale/pivot-parallax.html) · [Reproduce](REPRODUCE.md#position-crossover-and-anchored-readout)

The same layer 38 direction switched 574 of 768 last-letter predictions and 138 of 768 first-letter predictions on matched lists. On the last-letter task, removing the predicted output component restored only 20 of 183 D answers that had switched under both downstream settings. Subtracting the edit’s effect on the original two scores restored all 183. This decomposition uses an unedited reference for every prompt.

[Studies 418–420](experiments/cale/PIVOT_RIBBON.md) · [Explore](experiments/cale/pivot-ribbon.html) · [Reproduce](REPRODUCE.md#restricted-residual-and-vocabulary-readout)

On new B/D lists, exchanging a single direction restricted to residual streams 0 and 2 at layer 38 switched 562 of 768 predictions from a correct answer to the opposite ending. Restoring this direction during a full swap left zero switches. Erasing a predicted component in the B and D vocabulary rows attenuated the score response in all eight conditions. Only the four with B as the original answer passed both switch suppression and correct-answer recovery.

[Studies 414–417](experiments/cale/PIVOT_STRAND.md) · [Explore](experiments/cale/pivot-strand.html) · [Reproduce](REPRODUCE.md#residual-streams-and-downstream-clamps)

On held-out B/D lists, exchanging streams 0 and 2 together at layer 38 shifted 654 of 768 last-letter predictions from a correct answer to the other ending. The individual swaps shifted one and zero. A single direction estimated on earlier lists shifted 660. Restoring that component during a full swap left zero transfers. These are activation effects on one task. The single-direction test failed in some J/E and A/C conditions.

[Studies 410–413](experiments/cale/PIVOT_STENCIL.md) · [Explore](experiments/cale/pivot-stencil.html) · [Reproduce](REPRODUCE.md#convolution-edges-and-recipient-backgrounds)

Swapping the final layer-38 residual input between paired B and D lists while holding the attention output fixed reduced correct last-letter predictions from 764 to 56 out of 768. First-letter accuracy stayed at 768/768. An exploratory recount found 698 predictions of the opposite ending and zero for either rotation control. Swapping four filtered values and the gate reproduced the head’s relative score effect in eight B/D conditions. The responsible residual components remain unknown.

[Studies 407–409](experiments/cale/PIVOT_ARROW.md) · [Explore the interventions](experiments/cale/pivot-arrow.html) · [Reproduce](REPRODUCE.md#scalar-interchange-and-recipient-context)

On two fresh sets of lists, moving one predicted component of layer 38 head 5 reproduced 97.9–102.8% of the mean B–D score change from swapping the entire head. The tests did not establish equivalence within ±0.05 logits or a change in strict correctness. With the gate fixed, the value at position 61 contributed in all eight B–D conditions. No single position met the retention criterion. A separate held-out test across all three letter pairs and four wordings showed that the effect of the head signal depended on the recipient context.

[Studies 403–406](experiments/cale/PIVOT_HINGE.md) · [Explore the scores](experiments/cale/pivot-hinge.html) · [Reproduce](REPRODUCE.md#graded-lengths-and-learned-weights)

We predicted a B–D direction from the J–B and J–D signals in layer 38 head 5. On fresh lists, ablating this component in the learned projection reduced the score lost on a head swap from 1.925–2.997 to −0.049–0.046 logits. All eight B–D comparisons passed the relative retention and specificity tests with matched output rotations in study 406. None established equivalence within ±0.05 logits. The earlier fixed-weight controls failed to match the actual output changes. Even deleting the head’s entire projection left all 768 B and D answers correct before a swap.

[Studies 401–402](experiments/cale/PIVOT_TWIN.md) · [Explore 64 combinations](experiments/cale/pivot-twin.html) · [Reproduce](REPRODUCE.md#six-wording-paths-and-independent-pairs)

Across two independent sets of 192 pairs, layer 38 head 5 contributed most to the wording effect on the score lost when swapping that head between list endings. On fresh pairs, transferring the length of the difference signal had a larger effect than transferring its direction in all eight comparisons. None established equivalence to transferring the full difference within ±0.05 logits. The full head transfer between wordings gained and lost three strict wins each.

[Studies 399–400](experiments/cale/PIVOT_LEXEME.md) · [Explore the word and signal swaps](experiments/cale/pivot-lexeme.html) · [Reproduce](REPRODUCE.md#two-instruction-tokens-and-a-live-rerun)

Crossing two instruction tokens separated a reply cue from the verb. On a fresh set of lists, a single direction in the first input block reproduced the block’s mean effect on the layer 38 gain gap within ±0.03. With subsequent computations rerun, transferring that direction changed strict correctness in zero of 768 last-item trials ending in J. These trials repeat the same 192 lists across four phrasings.

[Studies 397–398](experiments/cale/PIVOT_VALVE.md) · [Explore the interventions](experiments/cale/pivot-valve.html) · [Reproduce](REPRODUCE.md#signal-direction-and-learned-injection)

On 192 fresh pairs, matching displacement lengths bounded the mean effect of switching directions within ±0.05 logits. On another 192 pairs, exchanging two layer 38 injection rows reversed the mean ordering of the two signals at fixed readout positions. Only the `report` prompts passed the full set of path and control tests. Neither study established a change in strict accuracy.

[Studies 395–396](experiments/cale/PIVOT_MIXER.md) separate the final residual from RMS scaling and the learned mixer. Value carried most of the score shift. On another 192 new pairs, stream four at its native reader exceeded the other three together. The second displacement produced a larger mean effect at reader four in all 16 last-item conditions. Universal reader dominance and strict accuracy changes were unconfirmed. [Factor swaps](experiments/cale/pivot-mixer.html) · [Cross all streams](experiments/cale/pivot-crossbar.html) · [Reproduction](REPRODUCE.md#direct-residual-and-final-mixer)

[Studies 393–394](experiments/cale/PIVOT_BYPASS.md) isolate the direct attention write at layer 38. On 192 new pairs, swapping only this write lowered the last-item lead of J by 0.664–1.117 with product 241 held fixed. Restoring it raised the lead by 0.673–1.273. The score effect exceeded the three other writes and four control directions. Changes in strict accuracy remain unconfirmed. [Compare the four writes](experiments/cale/pivot-bypass.html) · [Reproduction](REPRODUCE.md#attention-write-and-two-product-clamps)

**[Why the two inputs and their product move in opposite directions](experiments/cale/PIVOT_BILINEAR.md)**　On 192 new pairs with two wordings, both inputs moved toward the other item but the rounded product moved away on 363/384 last-item trials and 0/384 first-item trials. The original gate amplified the change in the up value. Transplanting only the product raised the lead of J while swapping head 5 reduced it. The original control missed its angle criterion. Reliable recovery of strict wins remains unconfirmed. [Explore individual pairs](experiments/cale/pivot-bilinear.html) · [Reproduction](REPRODUCE.md#product-arithmetic-and-independent-prompts)

**[Head 5 and two opposing effects](experiments/cale/PIVOT_PRISM.md)**　A 32-head survey selected the same head for both inputs of channel 241. On 192 fresh pairs with the primary wording, restoring only the gate improved the lead of J. Restoring both inputs reduced it. Head 5 alone changed no strict J wins in that condition. The other wording missed the baseline threshold, leaving the full replication unresolved. [Head comparison](experiments/cale/pivot-prism.html) · [Reproduction](REPRODUCE.md#head-selection-and-fresh-six-item-lists)

**[A path from layer 38 to gate 241](experiments/cale/PIVOT_FERRY.md)**　A survey of 80 residual writes identified attention in layer 38. On 144 new pairs, restoring one gate in layer 39 recovered 5 of 15 lost J wins. The initial control failed its direction check. Two perpendicular controls on the same subjects supported a conditional score effect. Reliable answer recovery remains unconfirmed. [80 writes](experiments/cale/pivot-port.html) · [Layer 34 examples](experiments/cale/pivot-ferry.html) · [Protocol](REPRODUCE.md#from-attention-to-the-final-gate)

**[Channel 241 and the score for J](experiments/cale/PIVOT_QUILL.md)**　On 192 new J/K pairs, removing one layer 39 column reduced the lead of J more than K under both last-item requests. Exchanging the gate or the up value separately moved the lead in opposite directions. The loss of strict wins fell short of replication. Restoring the column reproduced all 1,152 original states and scores. [Paired examples](experiments/cale/pivot-duet.html) · [512 columns](experiments/cale/pivot-quill.html) · [Pair protocol](REPRODUCE.md#a-prospective-test-of-channel-241) · [Column protocol](REPRODUCE.md#layer-39-columns-and-restored-coordinates)

**[Three coordinates of a letter](experiments/cale/PIVOT_ATLAS.md)**　Given the relevant quartet, a readout of the layer 39 shared output recovered the final letter on all 1,536 new prompts. Removing those coordinates cost two strict wins. Exchanging them with a rival never put that rival in first place in 4,608 trials. A separate injection test missed its control tolerance. The earlier batch effect reproduced using only the other prompts’ expert counts. [Batch and transfer](experiments/cale/pivot-atlas.html) · [Coordinate swaps](experiments/cale/pivot-plane.html) · [Transfer protocol](REPRODUCE.md#expert-counts-and-transfer-to-new-prompts) · [Removal protocol](REPRODUCE.md#unedited-answers-and-three-coordinates)

**[Same question, different batch](experiments/cale/PIVOT_RESCUE.md)**　Changing the other prompts turned 48 of 62 screened errors into correct answers. Matching the routed expert outputs restored every recorded score. On separate matched lists the shared vector in layer 39 raised the donor score in both cohorts. Reliable answer recovery remains unconfirmed. [Item view](experiments/cale/pivot-rescue.html) · [Reproduction](REPRODUCE.md#matched-stems-and-native-errors)

**[Inside the expert block](experiments/cale/PIVOT_EXPERTS.md)**　On fresh five-item lists, making the shared vector responsive raised the mixed rival’s relative score by 0.105 and 0.107. Overall amplification fell short of the all-groups criterion. A weaker effect on ABCD replicated. One original error flipped back to the correct answer. [Interactive results](experiments/cale/pivot-experts.html) · [Protocol](REPRODUCE.md#which-part-of-the-expert-block)

**[Where the rival signal travels](experiments/cale/PIVOT_CARRY.md)**　After mixing one rival into layer 34 heads 18 and 19, fixing all 11 downstream writes preserved 88.8% and 89.1% of the relative score effect. The original letter won all 768 trials per condition. [Explore the paired tests](experiments/cale/pivot-rival.html) · [Protocol](REPRODUCE.md#which-rival-and-which-path)

**[Remove and exchange the two heads](experiments/cale/PIVOT_SPLIT.md)**　Exchanging the two outputs raised the rival’s score on fresh lists. The [two-input means](experiments/cale/PIVOT_MIDPOINT.md) and [four-way test](experiments/cale/PIVOT_QUARTET.md) separate a change in the correct answer’s lead from the identity of the rival. [Comparison](experiments/cale/pivot-split.html) · [Protocol](REPRODUCE.md#layer-34-block-removal-and-natural-exchange)

**[Layer 34 heads and projection columns](experiments/cale/PIVOT_CONDUIT.md)**　Four heads carried most of the induced score change. Removing their output columns without the other interventions left 384/384 last-letter answers correct. [Offline comparison](experiments/cale/pivot-conduit.html) · [Reproduction](REPRODUCE.md#layer-34-heads-and-projection-columns)

**[Dose and downstream reads](experiments/cale/PIVOT_STRIDE.md)**　The immediate layer 34 path changed relative letter scores under a five-layer intervention. The stronger six-layer shift switched 359/384 last-letter answers and cost 97/384 first-letter answers. [Offline comparison](experiments/cale/pivot-stride.html) · [Reproduction](REPRODUCE.md#dose-and-downstream-reads)

**[Decoding and changing the last letter](experiments/cale/PIVOT_AXIS.md)**　A calibrated direction at layer 34 separated 384/384 binary examples. On 384 new lists editing that layer alone changed no winners. Joint edits switched 96, with no T to B switches. [All decisions](experiments/cale/pivot-axis.html) · [Replay](REPRODUCE.md#calibrated-components-and-layer-34)

**[Which letter crosses lists?](experiments/cale/PIVOT_ORDER.md)**　Changing the donor’s selected endpoint changed the transferred letter. Both recipient cues passed for last-letter donors. [Explore all pairs](experiments/cale/pivot-order.html) · [Replay](REPRODUCE.md#order-and-disjoint-letter-transfer)

**[A one-token delay in the answer path](experiments/cale/PIVOT_SPLICE.md)**　Two Korean prompts replicated a first-to-last shift through the next state update under both propagation settings. Joint changes attenuated that shift with a negative interaction in only one prompt. English and Python failed the original accuracy requirement. [Compare 312–317](experiments/cale/pivot-splice.html) · [Replay](REPRODUCE.md#single-temporal-edges-and-propagation)

**[From a value to the next state update](experiments/cale/PIVOT_STATE.md)**　In both native directions, passing only the change one token later reduced original choices and increased opposite choices over matched controls. The local recurrence predicted all 48 grouped readout changes within 7.6% relative RMS error. [Explore 306–309](experiments/cale/pivot-state.html) · [Replay 306–311](REPRODUCE.md#state-writes-and-filter-coefficients)

**[Where the projected value takes effect](experiments/cale/PIVOT_VALUE.md)**　Six late linear layers transmit an induced right-to-left choice through earlier state updates. Moving the signal one position earlier can also switch the answer. Removing either calibrated direction from V weights did not produce a replicated loss beyond matched controls. [Inspect](experiments/cale/pivot-value.html) · [Replay](REPRODUCE.md#value-routing-and-projection-edits)

**[Where the last token reads a direction](experiments/cale/PIVOT_ROUTE.md)**　Across six new panels the last token used the third-to-last position during layers 32–39 for the induced right-to-left change. Separate comparisons isolated a contribution from six linear layers and from projected values. Their intersection and necessity in unmodified inference remain open. [Inspect individual items](experiments/cale/pivot-route.html) · [Replay](REPRODUCE.md#sender-identity-and-late-readers)

**[Final-token read paths](experiments/cale/PIVOT_READS.md)**　After a controlled change at two newline positions, the last token could recover the right-to-left switch by reading earlier positions again starting at layer 28. Keeping only the change already at the final token through layer 27 failed the transfer criterion. [Toggle the readers](experiments/cale/pivot-reads.html) · [Replay](REPRODUCE.md#final-token-reads-and-repairs).

**[Two boundary sites and their order](experiments/cale/PIVOT_SLOTS.md)**　Layer 24 head 3 at the site after `assistant` contributed to switching the last letter to the first after an upstream edit. Native deletion failed the specificity test. Changing delimiters also broke some native gates. [Inspect individual decisions](experiments/cale/pivot-slots.html) · [Replay](REPRODUCE.md#two-boundaries-and-delimiter-order).

**[Two paths and a directional signal](experiments/cale/PIVOT_BRANCHES.md)**　After an earlier direction swap, two trailing newline sites in layer 24 head 3 helped switch the selected letter from right to left across two Korean prompt forms. Removing just column 406 failed the specificity test. [Replay](REPRODUCE.md#overlapping-routes-and-a-fixed-signal).

**[When head interventions change a choice](experiments/cale/PIVOT_TIMING.md)**　On fresh four-letter lists in Korean prompts, 16 heads changed right-to-left choices after an earlier signal. The reverse direction and a joint per-list prediction failed to replicate across conditions. [Replay the comparisons](REPRODUCE.md#timing-and-single-head-tests).

**[Where the direction signal arrives](experiments/cale/PIVOT_FACTOR.md)**　On 192 fresh lists the layer-27 effect replicated. The seven trailing positions failed the joint test in the second cohort when changing left to right. [Reproduce the comparisons](REPRODUCE.md#receiver-factorial).

**[Directional reads and a scalar intervention](experiments/cale/PIVOT_PATH.md)**　The layer-15 exchange still changed letter choices after removing pre-list changes at layer 27 on fresh lists. A frozen direction changed responses but missed a joint criterion on the second panel. [Viewer](experiments/cale/pivot.html) · [Replay](REPRODUCE.md#directional-reads-and-a-scalar-intervention).

**[How a left or right instruction changes a letter choice](experiments/cale/PIVOT.md)**　Swapping eight states before the first item after layer 15 reversed the choice on two Korean panels. Transferring attention outputs from layers 16–19 alone failed the two-way criterion. The earlier layer-27 observation used the same lists. Its independent test appears above. [Weight exchanges](experiments/cale/CROSSING.md) · [Ten-task screen](experiments/cale/SHELF.md) · [Replay](REPRODUCE.md#endpoint-signals-and-component-screens)

**[Causal tests of value weights and positions](experiments/cale/LOCUS.md)**　On two new 96-list panels, changing the first closing bracket alone lowered joint success from 89 to 1 and 85 to 3. Restoring that position alone did not reproduce every original preference. See the separate tests of key interactions and historical relabeling. [Viewer](experiments/cale/locus.html) · [Replay](REPRODUCE.md#causal-tests-of-value-weights-and-positions).

**[Conditional routes and the contribution of keys](experiments/cale/KEYPATH.md)**　Restoring the layer-31 key last raised the original choice count from 78 to 89 and 78 to 88 on two new sets of 96. The weight intervention uses historical examples. [Viewer](experiments/cale/keypath.html) · [Replay](REPRODUCE.md#conditional-routes-and-the-contribution-of-keys).

**[Three layers and projected values](experiments/cale/TRIO.md)**　The same four transfer and restoration tests succeeded on 85/96 and 78/96 unseen lists. The layer-25 choice control and the value-only preservation criterion failed. The head scan stayed closed. The follow-up reuses both cohorts. [Viewer](experiments/cale/trio.html) · [Replay](REPRODUCE.md#three-layers-and-projected-values).

**[Joint transfers in layers 27 and 31](experiments/cale/DUET.md)**　Opening just these two crossings led to 85/96 new-label wins in each fresh cohort. Closing both left 37 and 32 such wins. The prespecified substitution test failed. Key and value probes and the additional layer cuts reuse measured lists. [Viewer](experiments/cale/duet.html) · [Replay](REPRODUCE.md#joint-crossings-and-attention-projections).

**[The first bracket and the residual stream](experiments/cale/LIMB.md)**　After exchanging two label states, replacing only the incoming residual at the first bracket in block 24 led to the new label on 92/96 and 94/96 fresh lists. The switch, pass and cut predictions held jointly on 77/96 and 82/96. Both cohorts used the same first-slot Korean template. The later-layer sweep reuses 24 lists per cohort. [Inspect the 32 combinations](experiments/cale/limb.html) · [Replay](REPRODUCE.md#five-factors-and-later-attention).

**[Frozen first-letter vectors](experiments/cale/ATLAS.md)**　In the second cohort, a stored difference applied at the first closing bracket after swapping two label states led to the new answer on 93/96 lists. Combining differences measured from A reached 48/48 on the non-A subset. The full switch, block and keep sequence held on 84/96 and 40/48 respectively. This remains conditional on the first slot and a fixed question format. [Inspect individual trials](experiments/cale/atlas.html) · [Replay](REPRODUCE.md#frozen-first-letter-vectors).

**[Cross-list letter transport](experiments/cale/BANK.md)**　After controlling for expert load across positions, we changed two label states in a recipient and added the first bracket difference from a separate donor whose answer opposed its first label. In 96 fresh replication pairs, 90 recipients chose the new answer after addition versus 1 after subtraction. 88 showed the complete switch, block and keep pattern. The vector was recomputed per pair. [Explore](experiments/cale/bank.html) · [Replay](REPRODUCE.md#fixed-expert-grid-and-cross-list-transfer).

**[A one-position transfer test](experiments/cale/HINGE.md)**　On 96 fresh replication lists with the first option correct and the first two labels ascending, 4 singleton runs chose the swapped answer after copying two label states at output 23. Adding the first closing bracket raised that count to 92. All four choice conditions including block and keep at output 24 held on 86 lists, or 89 when isolating only the target’s expert computation. The second-slot control behaved differently. [Explore the cases](experiments/cale/hinge.html) · [Replay](REPRODUCE.md#single-recipient-bracket-tests).

**[Why the same question can yield a different choice](experiments/cale/DRIFT.md)** A target sentence was held fixed while seven peers changed. Padding each routed computation with zero rows in the opposite context’s per-expert counts reproduced the target's 40 layer outputs and four scores in both directions for all 768 replays on the existing lists. Switching layer zero alone never recovered all four scores. [Explore the layers](experiments/cale/drift.html) · [Independent checks on 192 new lists](experiments/cale/loads-audit.json) · [Replay](REPRODUCE.md#routing-count-replay)

**[Which closing bracket mattered?](experiments/cale/SPACING.md)** In 215, moving the two label states switched 2 of 192 first-slot ascending trials to the new answer. Including just the first closing bracket raised this to 187. Including just the second yielded 3. At layer 24 the two-bracket path passed on the original format and failed on the pooled 95-token conditions. [Compare the same visible prompt](experiments/cale/single.html) · [Reproduce](REPRODUCE.md#matched-token-boundaries)

**[What happens just after the labels?](experiments/cale/SPAN.md)** On the 384 first-option AB pairs of independent study 211, transferring two layer 23 label states changed the answer to B in 21 cases. Adding the two closing brackets raised this to 311. With both brackets and spaces, 288 choices switched from A to B relative to the label edit. Blocking or retaining those four changes at layer 24 gave both expected answers on 280 of those 288 pairs. The second option behaved differently. [Inspect the scores offline](experiments/cale/span.html) · [Reproduce the comparison](REPRODUCE.md#token-positions-after-the-labels)

**[Question and label crossover](experiments/cale/RECOMBINE.md)** In 209, moving two label states from a different question produced the answer for the original question under the new labels in 2,296 of 3,072 trials. Only four choices copied the donor answer. The first slot showed a directional bias. A separate joint-necessity test missed its 90% lower bound. [Inspect individual cases](experiments/cale/recombine.html) or [compare digit and context positions](experiments/cale/split-context.html).

**[From a weight row to the answer](REPRODUCE.md#input-tables)** In 209, exchanging only token rows switched the answer to the relabelled target on 3,053/3,072 inputs. Restoring and retaining the two label states at layer 23 met both predictions in 1,516 of 3,037 correct-to-swapped cases. The first pair showed a much weaker joint effect. A separate winner-pattern test failed matched controls.

**[What crosses layer 24?](experiments/cale/WRITE24.md)** In study 207, the incoming residual controlled the choice under all four combinations of the recorded attention and expert additions on 2,257 of 3,072 inputs. The same rule failed on 26 inputs that passed both endpoint checks. [Explore all eight combinations](experiments/cale/write24.html) · [Reproduce](REPRODUCE.md#layer-24-additions)

**[A replicated transfer with a failed control](experiments/cale/MATCH.md)** In study 207, moving two label states reversed 2,318 of 3,046 correct choices. Blocking the same positions one layer later restored 2,314. A donor preserving the answer still caused 1,849 reversals. These states can transmit a switch, but the test cannot identify a stored answer. [View the trials](experiments/cale/match.html)

[WSP timing review](experiments/cale/WSP_REVIEW.md) · [Programmed maze controls and intervention tests](experiments/cale/LOOPED_WSP.md) · [Track a run with Git](REPRODUCE.md#git-provenance)

**[Where does the answer change?](experiments/cale/RESEARCH_PLAN.md)** Studies 201–205 trace an answer choice through two layers. Study 205 recovered the earlier choice in 218 of 240 reversals after blocking two positions. The effect depends on the source layout. [Recompute the scores](REPRODUCE.md#paired-choices) or inspect the [paired intervention protocol](experiments/cale/match_plan.py) for 206–207.

**[Crossing a question with two new labels](REPRODUCE.md#question-crossover)** Studies 208–209 ask whether Qwen4 will choose B when the original answer was A and the donor answer is D. This prediction was fixed after inspecting 206, while 207 was running. [Protocol](experiments/cale/recombine_plan.py) · [Decision rules](experiments/cale/recombine_report.py) Native questions passed both gates at 3,048 and 3,056 correct out of 3,072. The [unmodified scores](experiments/cale/recombine-native.json) establish eligibility only.

[한국어 요약](README.ko.md) · [Results and limitations](RESULTS.md) · [GPU reproduction](REPRODUCE.md) · [Mask archive](evidence/qwen4-cross-masks.zip)

Can five examples identify useful channels in a mixture-of-experts model? We built masks from arithmetic or capital-city prompts, then swapped them on a separate test set. No gradient updates were made.

| Channels disabled | Mask | Arithmetic /20 | Capitals /20 |
|---|---|---:|---:|
| 0% | Original | 20 | 20 |
| 65% | Arithmetic A | 18 | 2 |
| 65% | Capitals A | 0 | 19 |
| 65% | Blend | 20 | 18 |
| 55% | Blend | 20 | 20 |

These are free-response content scores. The 55% blend scored 32/40 under strict formatting and generated 84% more tokens than the original. The test covers two narrow tasks. Masking alone establishes neither memory savings nor knowledge deletion.

[Physical pruning](PACKED.md) reduced total tensor payload by 31.17%. The exact reader reproduced all 40 response records. The direct reader preserved content scores and changed 32 final texts.

[Stages 5–8](WSP.md) test sparse edits against decoding, extract a sorting mask and compare combinations on unseen items.

[Stages 9–15](LIBRARY.md) compare the shared core, automatic routing, quantization and transplant controls on 1,000 new four-way questions. The independent runner scored 710/1,000 compared with 747/1,000 for the original. The release includes 18 masks, answer labels and reproduction code.

[Stage 16](REPLICATION.md) tests 30 new random masks and the earlier seed on another 1,000 questions. The new masks averaged 66.11% against 73.7% for the original. The earlier mask scored 69.0% on this panel.

## Check the evidence on CPU

From the repository root, use Python 3.12.

```sh
cd labs/circuit_library
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.cale.verify_public
python -m experiments.cale.wsp_library evidence
python -m experiments.cale.lab_verify evidence
python -m experiments.cale.replication_report evidence
python -m pytest -q tests
```

The verifier checks published scores, paired comparisons and the initial 78 masks without downloading a model. Optional tests use the GPU software stack. The [CSV](evidence/cross-items.csv) contains one row per condition and question. This fork's study is independent of the upstream prototype benchmarks. The original Cale license and attribution remain in [LICENSE](../../LICENSE).
