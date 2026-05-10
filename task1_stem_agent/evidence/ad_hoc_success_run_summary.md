# Ad-Hoc Successful Specialization Evidence

## Run

- Command: `.venv/bin/stem-agent run --name evidence-ad-hoc-plant-care --prompt "Create a reusable specialist for household plant-care notes. It reads a messy note and returns plant_actions, plant_risks, missing_information, evidence_cues, and care_priority. Notes: The monstera has yellow lower leaves after being watered three times this week. The basil on the kitchen sill is wilting by noon even though the soil is damp. The snake plant has not been watered for five weeks but looks firm. The west window gets harsh afternoon sun. I do not know when the monstera was last repotted. Mia can move plants tonight, and Leo can check drainage holes tomorrow." --max-retries 3`
- Run id: `20260510T125305657759Z`
- Final status: `self_evolved`
- Model: `gpt-5.4`
- Run summary: `runs/evidence_ad_hoc_plant_care/20260510T125305657759Z/run_summary.md`
- Trace: `runs/evidence_ad_hoc_plant_care/20260510T125305657759Z/trace.jsonl`
- Adopted specialist: `adopted_specialists/household_plant_care_note_structurer_0_3cc7656c`

## Interpretation

This was not a quantitative benchmark. The prompt had no visible gold or hidden
gold records, so the numeric score fields intentionally stayed at `0.0000`.

The point of this run was to test the ad-hoc path on a simple new domain:
household plant-care notes. It shows the stem runtime analyzing an unfamiliar
prompt, scouting relevant context, synthesizing candidate specialist
architectures, sandboxing generated Python, applying the ad-hoc contract gate,
adopting a specialist, and executing it.

## Outcome

The first synthesis produced three sandbox-valid candidates. All three passed
the ad-hoc contract gate; the runtime selected the
`household_plant_care_note_structurer` candidate and adopted it.

The adopted specialist extracted concrete plant-care signals from the prompt:

- plant actions for monstera, basil, and snake plant;
- risks such as likely overwatering stress, harsh afternoon sun, and damp-soil
  wilting;
- missing information such as repotting history, drainage, and soil dryness;
- evidence cues copied from the note;
- care priority: `high`.

## Why This Matters

The dataset-backed runs provide the measured before/after evidence. This ad-hoc
run shows the other side of the stem-agent claim in a more intuitive domain:
given a new prompt without a prepared benchmark, the runtime can still scout,
synthesize, validate, adopt, and execute a task-specific capability.
