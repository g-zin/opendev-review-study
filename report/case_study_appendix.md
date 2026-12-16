# Supplementary Case Study Dossiers: OpenDev November 2026 (C1 to C6)

**Companion to:** [`report/REPORT.pdf`](REPORT.pdf) ([Markdown](REPORT.md)) | **Subject System:** OpenDev Gerrit (`https://review.opendev.org`, November 2026 UTC)

To evaluate whether our statistical findings hold inside real Gerrit discussions, we inspected six closed November 2026 changes from initial upload to closure. We purposively selected these six cases across four OpenDev organizations (`openstack`, `starlingx`, `wandertracks`, and `airship`), pairing high-comment debates with AI-reviewed, CI-heavy, and zero-comment baseline cases to guard against cherry-picking. The cases are ordered by hypothesis (H1 to H4), anchored with live Gerrit screenshots, and every count and verbatim quote is extracted programmatically via `python src/case_studies.py` (verified by `tests/test_case_studies.py`).

---

## Summary of Inspected Cases

| Case | Change # | Project | Status | Human / AI Comments | Primary Hypothesis Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C1** | [`#1008081`](https://review.opendev.org/c/openstack/nova-specs/+/1008081) | `openstack/nova-specs` | MERGED | 393 human / 0 AI | Divergent pushback and multi-reviewer debate converging to merge (H1, H2a, H3, H4c) |
| **C2** | [`#994248`](https://review.opendev.org/c/starlingx/test/+/994248) | `starlingx/test` | ABANDONED | 64 human / 0 AI | Repeated `-1` votes with no positive vote stalling into abandonment (H1, H2a nuance) |
| **C3** | [`#1002555`](https://review.opendev.org/c/wandertracks/wandertracks/+/1002555) | `wandertracks/wandertracks` | MERGED | 0 human / 10 AI | Autonomous AI reviewer catching security flaws prior to human `+2` approval (H2b, H3b) |
| **C4** | [`#992210`](https://review.opendev.org/c/openstack/cyborg-tempest-plugin/+/992210) | `openstack/cyborg-tempest-plugin` | MERGED | 22 human / 16 AI | Hybrid human and AI review across 16 iterative patch sets, including human correction of an AI error (H2b, H3a, H1) |
| **C5** | [`#1012810`](https://review.opendev.org/c/airship/promenade/+/1012810) | `airship/promenade` | MERGED | 11 author-only / 0 AI | 52 patch sets and 20 rechecks driven by CI debugging and author self-notes, with 0 outside comments (H4b, H3 nuance) |
| **C6** | [`#1015205`](https://review.opendev.org/c/openstack/ironic/+/1015205) | `openstack/ironic` (`stable/2026.2`) | MERGED | 0 human / 0 AI | 196-LOC backport already vetted on `master` merging with 0 inline comments (H4a baseline) |

---

## Case 1 (C1): Change `#1008081` (`openstack/nova-specs`, MERGED)

**Primary Focus:** H1 (Divergent Merge)

- **Link and Metrics:** [review.opendev.org/c/openstack/nova-specs/+/1008081](https://review.opendev.org/c/openstack/nova-specs/+/1008081) | 393 human inline comments (261 reviewer, 132 author), 0 AI inline, 9 CI messages, 0 rechecks, 7 patch sets, 7 human reviewers, +560 / -0 LOC (1 file), 44.0 days.
- **Review Narrative:** Dan Smith submitted an early Nova architectural specification for cross-cell live migration and invited reviewers to refine the design. Three core reviewers voted `Code-Review -1` on Patch Set 1 (generating 210 inline comments alone), debating API versioning and network constraints. Subsequent patch sets exhibited divergent voting, with `Code-Review +2` approvals appearing alongside `Code-Review -2` and `Code-Review -1` pushback before remaining concerns were resolved or deferred to follow-up work and the specification merged.
- **Verbatim Quotes:**
  > "Note to reviewers: this is not quite final form yet. Several of the things in the work items list are still things I want to bake into the spec itself." (Dan Smith, Author, PS1, `/PATCHSET_LEVEL`)
  >
  > "I'm on the side of being pragmatic here. Getting it right will not happen while we iterating on it locally or in gerrit. It happens when we ship it to real customers and they start doing weird things with it." (Balazs Gibizer, Reviewer, PS1, `cross-cell-live-migration.rst:91`)
- **Hypothesis Assessment:**
  - **Supports H1, H2a, and H3:** Reviewer pushback (`-2` and `-1` converging to `+2`), 7 active human reviewers, and 7 iterative patch sets co-occurred with the largest comment count in our November 2026 corpus.
  - **Supports H4:** This primary-branch (`master`) specification had minimal CI activity (9 Zuul messages, 0 rechecks) and converged to `MERGED` rather than `ABANDONED`.

![C1 Gerrit header showing 7 reviewers and 120 resolved threads](../figures/cases/case1_1008081_1.png)
*Figure C1a (Change overview): Merged `openstack/nova-specs` header showing 7 core reviewers (`Sylvain Bauza +2`, `gibi +2`, `melwitt +1`, `Ghanshyam M... +1`, `sean mooney`, `stephenfin`, `uggla`) alongside 120 resolved and 9 unresolved comment threads.*

![C1 change log showing divergent +2 and -2/-1 votes converging to Workflow +1](../figures/cases/case1_1008081_2.png)
*Figure C1b (Divergent vote timeline): `Sylvain Bauza` and `gibi` cast `Code-Review +2` directly above `sean mooney` casting `Code-Review -2` and `Code-Review -1` ("still need at least 1 more revision"), followed by Patch Sets 5 to 7 and `Sylvain Bauza`'s final `Workflow +1` approval.*

---

## Case 2 (C2): Change `#994248` (`starlingx/test`, ABANDONED)

**Primary Focus:** H1 (Negative-Only Stall)

- **Link and Metrics:** [review.opendev.org/c/starlingx/test/+/994248](https://review.opendev.org/c/starlingx/test/+/994248) | 64 human inline comments (34 reviewer, 30 author), 0 AI inline, 6 CI messages, 0 rechecks, 12 patch sets, 1 human reviewer, +899 / -0 LOC (12 files), 137.4 days.
- **Review Narrative:** A low-volume contributor (2 closed changes in November) uploaded an 899-LOC automated test suite that violated StarlingX's object-oriented keyword conventions. Core reviewer Christian Roy posted `Code-Review -1` and `Workflow -1` on Patch Set 8 (27 reviewer comments) and again on Patch Set 12 (7 comments). Despite Zuul passing `Verified +1` on 6 of 12 revisions (every revision Zuul ran on), no further revisions or positive votes occurred over the next four-plus months, and the reviewer abandoned the change as deprecated on November 6.
- **Verbatim Quotes:**
  > "No globals. Keywords should all end in .keywords.py and be contained in an object-oriented class." (Christian Roy, Reviewer, PS8, `calico_test_setup.py:16`)
  >
  > "This shouldn't be need [sic] inside a test case. The keywords should be formatting the outputs nicely." (Christian Roy, Reviewer, PS12, `test_calico_connectivity.py:37`)
- **Hypothesis Assessment:**
  - **Supports H1 and H3:** Repeated negative votes without any positive vote on an 899-LOC, 12-patch-set change generated 64 inline comments before stalling into abandonment (consistent with our 2.0% merge rate for negative-only reviews).
  - **Adds nuance to H2a:** A single reviewer guiding a newer contributor generated 64 inline comments without requiring multiple reviewers.

![C2 change log showing negative-only Code-Review -1 and Workflow -1 ending in Abandonment](../figures/cases/case2_994248.png)
*Figure C2 (Negative-only stall): Although Zuul passed `Verified +1` on 6 of 12 revisions (every revision Zuul ran on), `Christian Roy` posted `Code-Review -1` and `Workflow -1` on Patch Set 8 (27 comments), the author replied (26 and 4 responses) across Patch Sets 9 to 12, a second `-1` landed on Patch Set 12 (7 comments) on June 23, and the change remained without any positive vote until abandonment on November 6 (`Abandoned Deprecated Review`).*

---

## Case 3 (C3): Change `#1002555` (`wandertracks/wandertracks`, MERGED)

**Primary Focus:** H2b (Autonomous AI-to-AI Review)

- **Link and Metrics:** [review.opendev.org/c/wandertracks/wandertracks/+/1002555](https://review.opendev.org/c/wandertracks/wandertracks/+/1002555) | 0 human inline comments (1 vote message), 10 AI inline comments, 3 CI messages, 0 rechecks, 6 patch sets, 1 human + 1 AI reviewer, +533 / -0 LOC (2 files), 86.7 days.
- **Review Narrative:** On human-only metrics, this 533-LOC peer-presence design plan appears unreviewed (0 human inline comments). Inspecting the full discussion shows that autonomous review agent `Archon Spren` posted `Code-Review -1` five times (PS1 to PS5), identifying real privacy and cryptographic token-forgery flaws in coding agent `Sword Nimi`'s proposal. After `Sword Nimi` revised the architecture in Patch Set 6, `Archon Spren` voted `Code-Review +1` within the same minute, and human maintainer Monty Taylor stamped `Code-Review +2` and `Workflow +1` 15 minutes later with zero human inline text.
- **Verbatim Quotes:**
  > "Every group member receives the shared `presence_secret`, knows the other member IDs, and can therefore compute any member's valid token for any epoch." (Archon Spren, AI Reviewer, PS1, `doc/plans/peer-presence.md:269`)
  >
  > "Right, it did not fail closed for an offline advertiser. PS6 takes the suggested shape. The long-lived key never leaves the server." (Sword Nimi, AI Author, PS5, `doc/plans/peer-presence.md:393`)
- **Hypothesis Assessment:**
  - **Explains H2b's AI sensitivity check:** AI-authored patches are not bypassing review. An autonomous AI reviewer performs multi-round inline critique before human approval, which explains why counting AI comments reduces the Human-vs.-AI gap from $\delta = +0.456$ to a non-significant $\delta = -0.052$ ($p_{\text{adj}} = 0.2397$).
  - **Explains H3b's churn dilution:** Large AI-authored patches with zero human comments (533 LOC here) pull down the overall rank correlation between patch churn and human inline comments.

![C3 change log showing Sword Nimi and Archon Spren loop followed by Monty Taylor +2 merge](../figures/cases/case3_1002555_1.png)
*Figure C3a (Agent-to-agent review loop): `Sword Nimi [coding agent]` iterates across Patch Sets 4 to 6 while `Archon [review agent]` holds `Code-Review -1` until all security blockers are resolved on Patch Set 6 (`Code-Review +1` at 9:00 AM EST / 14:00 UTC), followed 15 minutes later by human maintainer `Monty Taylor` stamping `Code-Review +2` and `Workflow +1` with no inline text.*

![C3 inline diff threads showing Sword Nimi responding to Archon's security findings](../figures/cases/case3_1002555_2.png)
*Figure C3b (Substantive AI inline critique): `Sword Nimi [coding agent]` replies directly to `Archon [review agent]` on `doc/plans/peer-presence.md` lines `#279` and `#316`, replacing boolean consent flags with append-only consent rows and replacing the shared group secret with per-user HMAC keys and SHA-256 commitments.*

---

## Case 4 (C4): Change `#992210` (`openstack/cyborg-tempest-plugin`, MERGED)

**Primary Focus:** H2b (Hybrid Human and AI Review) and H3a (Iterative Patch Sets)

- **Link and Metrics:** [review.opendev.org/c/openstack/cyborg-tempest-plugin/+/992210](https://review.opendev.org/c/openstack/cyborg-tempest-plugin/+/992210) | 22 human inline comments (13 reviewer, 9 author) + 16 AI inline comments (38 total), 42 CI messages, 0 rechecks, 16 patch sets, 2 human + 1 AI reviewer, +228 / -1 LOC (2 files), 171.4 days.
- **Review Narrative:** Chandan Kumar submitted a 229-LOC Tempest integration test linking Cyborg and Placement. Across 16 patch sets, human reviewers Sean Mooney and Joan Gilabert posted `Code-Review -1` and uncovered a service-level defect in Cyborg itself that required a linked upstream fix. Simultaneously, automated LLM reviewer `teim-ci` inspected 9 patch sets and identified localized code bugs (such as failing to strip the `0x` hex prefix). On Patch Set 15, Joan Gilabert also identified and corrected a high-confidence false positive from `teim-ci` before the patch merged on Patch Set 16.
- **Verbatim Quotes:**
  > "The config help text advertises '0xABCD:0xabcd' as a valid entry format, but _find_rp_by_product builds the product trait with product_id.upper() without stripping the 0x prefix." (teim-ci, AI Reviewer, PS6, `test_placement_integration.py:79`)
  >
  > "I don't think this is accurate, the `placement_min_microversion` will be consumed via... `ScenarioTest`" (Joan Gilabert, Human Reviewer, PS15, `test_placement_test_devices.py:42`)
- **Hypothesis Assessment:**
  - **Supports H1 and H3a:** Even at a moderate diff size (229 LOC), divergent `-1` to `+2` pushback across 16 patch sets produced 22 human comments, illustrating why iteration count correlates more strongly with discussion than static size.
  - **Contrasts with C3 on H2b:** On human-authored OpenStack code, the AI reviewer complemented human reviewers rather than replacing them, and human verification remained necessary to catch false positives.

![C4 inline thread showing human reviewer Joan Gilabert correcting teim-ci on line 42](../figures/cases/case4_992210_2.png)
*Figure C4 (Human verification of an AI review): On `test_placement_test_devices.py` line `#42` (Patch Set 15), automated reviewer `teim-ci` flags `placement_min_microversion` as a high-severity defect (`Confidence: 0.85`). Roughly 3.3 days later (Nov 12 EST / Nov 13 UTC to Nov 16 UTC), human reviewer `jgilaber` (Joan Gilabert) links directly to Tempest's `ScenarioTest` inheritance to correct the claim, and `sean mooney` acknowledges the correction prior to merge.*

---

## Case 5 (C5): Change `#1012810` (`airship/promenade`, MERGED)

**Primary Focus:** H4b (CI Recheck Friction) and H3 Nuance (Author Self-Notes)

- **Link and Metrics:** [review.opendev.org/c/airship/promenade/+/1012810](https://review.opendev.org/c/airship/promenade/+/1012810) | 11 author-only inline comments (0 from outside reviewers), 0 AI inline, 56 CI messages, 20 rechecks, 52 patch sets, 3 human reviewers, +3,757 / -1,554 LOC (42 files, modifies Zuul CI playbooks), 5.5 days.
- **Review Narrative:** On aggregate table metrics, this 5,311-LOC change with 52 patch sets and 11 inline comments appears heavily debated. Thread inspection reveals that **zero outside reviewers posted an inline comment**. Author Alexey used Patch Sets 1 to 49 to debug Zuul gate playbooks (20 pure `recheck` commands plus one misspelled `"reacheck"` command on PS21 that bypassed our exact regex) and posted 10 personal TODO and `Done` self-reminders on Patch Sets 50 and 51 before three teammates stamped `+2`, `+1`, and `+2` on Patch Set 52.
- **Verbatim Quotes:**
  > "reacheck" (Alexey, Author CI-trigger typo, PS21, `/PATCHSET_LEVEL`)
  >
  > "make an override for day1 in gate like it was done for day2. keep here the app version probably" (Alexey, Author self-note, PS51, `ssh-orchestration-ca.yaml:126`)
- **Hypothesis Assessment:**
  - **Strongly supports H4b:** 20 rechecks, 56 CI messages, and Zuul CI playbook edits created substantial build churn without generating any external code-review debate (matching our null CI-file result, $p_{\text{adj}} = 0.5310$).
  - **Adds caution to H3:** Large diffs (5,311 LOC) and high patch-set counts (52) can reflect CI debugging and personal author checklists rather than reviewer disagreement.

![C5 change log showing rapid recheck loop followed by zero-comment +2/+1/+2 approvals](../figures/cases/case5_1012810_1.png)
*Figure C5a (CI recheck loop): Author `Alexey` issues three consecutive `recheck` triggers between Zuul runs on Patch Set 50, uploads Patch Sets 51 and 52 with personal notes (4, 1, and 5 comments), and receives zero-comment approvals (`Sergiy Markin +2`, `Aleksei Chekunov +1`, `Dustin Spears +2`, plus author `Alexey +2 / Workflow +1`) on Patch Set 52.*

![C5 Comments tab showing all inline threads are Alexey leaving TODO notes and replying Done to himself](../figures/cases/case5_1012810_2.png)
*Figure C5b (Author self-review checklist): The Gerrit `Comments` tab (`8 resolved` threads total: 5 file-level TODO/Done threads totaling 10 comments on `ssh-orchestration-ca.yaml` and Zuul playbooks, plus 3 `/PATCHSET_LEVEL` PS21 triggers, leaving 11 author-only entries after filtering 2 exact `"recheck"` triggers) confirms that every inline thread consists of author `Alexey` leaving reminders and replying `"Done"` to himself, with zero comments from outside reviewers.*

---

## Case 6 (C6): Change `#1015205` (`openstack/ironic`, `stable/2026.2`, MERGED)

**Primary Focus:** H4a (Clean Backport Baseline)

- **Link and Metrics:** [review.opendev.org/c/openstack/ironic/+/1015205](https://review.opendev.org/c/openstack/ironic/+/1015205) | 0 human inline comments (2 vote messages), 0 AI inline, 4 CI messages, 0 rechecks, 1 patch set, 2 human reviewers, +182 / -14 LOC (8 files), 6.1 days.
- **Review Narrative:** An active Ironic maintainer cherry-picked an approved feature fix onto `stable/2026.2`. Although this backport modified 196 LOC across 8 files (comparable in churn to C4's 229 LOC, touching 4 times more files, and reviewed by the exact same number of human reviewers: 2), all design decisions had already been settled on `master`. Zuul passed cleanly on Patch Set 1, and two core reviewers gave `Code-Review +2` and `Workflow +1` approval 16 minutes apart (merging 1h 32m later after the Zuul gate run, 2:56 PM to 4:28 PM EST / 19:56 to 21:28 UTC) with zero inline comments.
- **Verbatim Approval Record (No Inline Comments):**
  > `Patch Set 1: Code-Review+2` (cid, Reviewer, PS1, 19:40 UTC)
  >
  > `Patch Set 1: Code-Review+2 Workflow+1` (Jay Faulkner, Reviewer, PS1, 19:56 UTC)
- **Hypothesis Assessment:**
  - **Supports H4a and H1:** Backports of previously vetted code rarely trigger pushback or inline discussion (consistent with our 6.5x higher high-comment rate on primary branches among human-owned patches: 21.6% vs. 3.3%, and 7.9x across all patches).
  - **Nuances H3b:** Paired against C4, C6 touched 4 times as many files at a similar line count yet needed zero comments because no unresolved technical questions remained.

![C6 Gerrit page showing Cherry pick of master, No comments, and two +2 votes 16 minutes apart](../figures/cases/case6_1015205_backport.png)
*Figure C6 (Clean zero-comment backport): Shows the `Cherry pick of 1010315,2` link (already merged on `master` in the top-right box), `Comments: No comments` in the middle tab, and the complete Patch Set 1 log below: Zuul passes `Verified +1`, `cid` posts `Code-Review +2` (2:40 PM EST / 19:40 UTC), and `JayF` posts `Code-Review +2` and `Workflow +1` 16 minutes later (2:56 PM EST / 19:56 UTC).*

---

## Cross-Case Takeaways (H1 to H4)

- **H1 (Reviewer Pushback and Mixed-Vote Lifecycles):** Our strongest correlate. When `-1` or `-2` pushback is followed by `+2` votes, threads grow deep and typically merge (C1, C4). When negative votes never receive a positive vote, reviews stall and close abandoned (C2).
- **H2 (Human Reviewers vs. Bot and AI-Agent Authors):** More human reviewers generally broaden discussion (C1), although a single reviewer mentoring a newcomer can still produce a long thread (C2). In late 2026, autonomous AI reviewers either handle inline security review prior to human approval on AI-authored patches (C3) or provide supplemental defect checks that humans still verify (C4).
- **H3 (Patch Size and Iterative Revisions):** Patch-set count aligns more closely with real discussion than line count (C1, C2, and C4 vs. C6), but qualitative inspection highlights two important caveats: high patch-set counts can stem from CI debugging and author self-notes (C5), and large AI-authored diffs shift their critique into AI inline comments (C3).
- **H4 (Branch Context, CI Friction, and Outcome):** Primary-branch proposals attract far more discussion than cherry-picked backports (C1 to C4 vs. C6), CI rechecks and Zuul playbook edits add build overhead without sparking external review debate (C5), and heavy comment volume usually marks constructive convergence toward merge rather than abandonment (C1, C4).
