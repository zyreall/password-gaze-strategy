# Audit report for P4

## Source

- Raw file stem: `P4`
- Raw rows: 239725
- Trials (unique `trial_id`): 4

## Kept columns (whitelist)

Recording timestamp, Participant name, Recording name, Event, Event value, Eye movement type, Eye movement type index, Gaze event duration, Gaze point X, Gaze point Y, Fixation point X, Fixation point Y, Validity left, Validity right, Pupil diameter left, Pupil diameter right

## Missingness (per kept column)

| column                  | dtype   |   missing_rate |
|:------------------------|:--------|---------------:|
| Recording timestamp     | int64   |    0           |
| Participant name        | int64   |    0           |
| Recording name          | object  |    0           |
| Event                   | object  |    0.998694    |
| Event value             | float64 |    1           |
| Eye movement type       | object  |    0.000700803 |
| Eye movement type index | float64 |    0.000700803 |
| Gaze event duration     | float64 |    0.000700803 |
| Gaze point X            | float64 |    0.800747    |
| Gaze point Y            | float64 |    0.800747    |
| Fixation point X        | float64 |    0.0661383   |
| Fixation point Y        | float64 |    0.0661383   |
| Validity left           | object  |    0.797201    |
| Validity right          | object  |    0.797201    |
| Pupil diameter left     | float64 |    0.801911    |
| Pupil diameter right    | float64 |    0.801739    |

## Strategy label distribution

| strategy_label   |   count |
|:-----------------|--------:|
| exploratory      |       3 |
| focused          |       1 |

## Trial-level feature schema

Columns in trial-level CSV:

- trial_id
- source_file
- participant_name
- recording_name
- n_rows
- valid_left_ratio
- valid_right_ratio
- fixation_count
- saccade_count
- fixation_ratio
- saccade_ratio
- gaze_event_duration_mean
- gaze_event_duration_std
- gaze_dispersion
- fixation_dispersion
- pupil_mean
- pupil_std
- focused_score
- exploratory_score
- effortful_score
- hesitant_score
- strategy_label

Labels are derived **purely by rule-based z-scored combinations** of
`gaze_dispersion`, `saccade_ratio`, `gaze_event_duration_mean`,
`gaze_event_duration_std`, `pupil_mean`, and `pupil_std`.
