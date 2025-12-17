# Audit report for P1

## Source

- Raw file stem: `P1`
- Raw rows: 474547
- Trials (unique `trial_id`): 7

## Kept columns (whitelist)

Recording timestamp, Participant name, Recording name, Event, Event value, Eye movement type, Eye movement type index, Gaze event duration, Gaze point X, Gaze point Y, Fixation point X, Fixation point Y, Validity left, Validity right, Pupil diameter left, Pupil diameter right

## Missingness (per kept column)

| column                  | dtype   |   missing_rate |
|:------------------------|:--------|---------------:|
| Recording timestamp     | int64   |    0           |
| Participant name        | object  |    0           |
| Recording name          | object  |    0           |
| Event                   | object  |    0.998771    |
| Event value             | float64 |    1           |
| Eye movement type       | object  |    0.000520496 |
| Eye movement type index | float64 |    0.000520496 |
| Gaze event duration     | float64 |    0.000520496 |
| Gaze point X            | float64 |    0.80144     |
| Gaze point Y            | float64 |    0.80144     |
| Fixation point X        | float64 |    0.0745174   |
| Fixation point Y        | float64 |    0.0745174   |
| Validity left           | object  |    0.797143    |
| Validity right          | object  |    0.797143    |
| Pupil diameter left     | float64 |    0.804095    |
| Pupil diameter right    | float64 |    0.806799    |

## Strategy label distribution

| strategy_label   |   count |
|:-----------------|--------:|
| focused          |       4 |
| exploratory      |       3 |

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
