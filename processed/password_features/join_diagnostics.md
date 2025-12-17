# Join Diagnostics: Gaze ↔ Password Data

## Gaze dataset: all_trial_features_labeled.csv
- Rows: 62
- Columns (22):
`trial_id`, `source_file`, `participant_name`, `recording_name`, `n_rows`, `valid_left_ratio`, `valid_right_ratio`, `fixation_count`, `saccade_count`, `fixation_ratio`, `saccade_ratio`, `gaze_event_duration_mean`, `gaze_event_duration_std`, `gaze_dispersion`, `fixation_dispersion`, `pupil_mean`, `pupil_std`, `focused_score`, `exploratory_score`, `effortful_score`, `hesitant_score`, `strategy_label`

### Candidate key columns (gaze)
- **participant**: `trial_id`, `participant_name`, `valid_left_ratio`, `valid_right_ratio`
- **recording**: `trial_id`, `recording_name`
- **trial_id**: `trial_id`

## Password dataset `final_passwords`
- File: `final_passwords stage 1.xlsx`
- Rows: 368
- Columns (7):
`password`, `entopy`, `mapped system score from 1 to 5`, `participant rounded rating 1-5`, `Participant ID`, `Phone or Laptop`, `strong vs weak`

### Candidate key columns (`final_passwords`)
- **participant**: `participant rounded rating 1-5`, `Participant ID`

#### First 5 rows of candidate key columns

 participant rounded rating 1-5  Participant ID
                            4.0             1.0
                            4.0             1.0
                            4.0             1.0
                            5.0             1.0
                            4.0             1.0

### Join Option 1: common `trial_id`
- Used: False
- Reason: No trial_id column in one or both datasets

### Join Option 2: participant + '__' + recording
- Used: False
- Reason: Missing participant/recording columns in one or both datasets

### Join Option 3: participant + module + nearest timestamp (NOT attempted)
- Skipped by design to avoid introducing heuristic joins without explicit specification.

## Password dataset `block1_form`
- File: `Block 1 Password Strength Detection (Responses) - Form Responses 1.csv`
- Rows: 15
- Columns (27):
`Timestamp`, `Participant ID`, `Phone or Laptop`, `Please enter a weak Password`, `Kindly rate the strength of the entered password`, `Please enter a weak Password.1`, `Kindly rate the strength of the entered password.1`, `Please enter a Strong Password`, `Kindly rate the strength of the entered password.2`, `Please enter a Weak Password`, `Kindly rate the strength of the entered password.3`, `Please enter a Strong Password.1`, `Kindly rate the strength of the entered password.4`, `Please enter a Strong Password.2`, `Kindly rate the strength of the entered password.5`, `Please enter a Weak Password.1`, `Kindly rate the strength of the entered password.6`, `Please enter a Weak Password.2`, `Kindly rate the strength of the entered password.7`, `Please enter a Weak Password.3`, `Kindly rate the strength of the entered password.8`, `Please enter a Strong Password.3`, `Kindly rate the strength of the entered password.9`, `Please enter a Strong Password.4`, `Kindly rate the strength of the entered password.10`, `Please enter a Strong Password.5`, `Kindly rate the strength of the entered password.11`

### Candidate key columns (`block1_form`)
- **participant**: `Participant ID`
- **time**: `Timestamp`

#### First 5 rows of candidate key columns

 Participant ID          Timestamp
              1  9/9/2019 14:59:01
              2 9/10/2019 12:18:25
              3 9/10/2019 13:01:10
              4 9/10/2019 13:40:35
              5 9/10/2019 15:27:06

### Join Option 1: common `trial_id`
- Used: False
- Reason: No trial_id column in one or both datasets

### Join Option 2: participant + '__' + recording
- Used: False
- Reason: Missing participant/recording columns in one or both datasets

### Join Option 3: participant + module + nearest timestamp (NOT attempted)
- Skipped by design to avoid introducing heuristic joins without explicit specification.

## Password dataset `block2_form`
- File: `Block 2 Password Strength Detection (Responses) - Form Responses 1.csv`
- Rows: 15
- Columns (27):
`Timestamp`, `Participant ID`, `Phone or Laptop`, `Please enter a weak Password`, `Kindly rate the strength of the entered password`, `Please enter a Strong Password`, `Kindly rate the strength of the entered password.1`, `Please enter a Strong Password.1`, `Kindly rate the strength of the entered password.2`, `Please enter a Strong Password.2`, `Kindly rate the strength of the entered password.3`, `Please enter a Strong Password.3`, `Kindly rate the strength of the entered password.4`, `Please enter a Weak Password`, `Kindly rate the strength of the entered password.5`, `Please enter a Strong Password.4`, `Kindly rate the strength of the entered password.6`, `Please enter a Weak Password.1`, `Kindly rate the strength of the entered password.7`, `Please enter a Weak Password.2`, `Kindly rate the strength of the entered password.8`, `Please enter a Strong Password.5`, `Kindly rate the strength of the entered password.9`, `Please enter a Weak Password.3`, `Kindly rate the strength of the entered password.10`, `Please enter a Weak Password.4`, `Kindly rate the strength of the entered password.11`

### Candidate key columns (`block2_form`)
- **participant**: `Participant ID`
- **time**: `Timestamp`

#### First 5 rows of candidate key columns

 Participant ID          Timestamp
            NaN                NaN
            2.0 9/10/2019 12:13:33
            3.0 9/10/2019 13:05:05
            4.0 9/10/2019 13:45:07
            5.0 9/10/2019 15:38:33

### Join Option 1: common `trial_id`
- Used: False
- Reason: No trial_id column in one or both datasets

### Join Option 2: participant + '__' + recording
- Used: False
- Reason: Missing participant/recording columns in one or both datasets

### Join Option 3: participant + module + nearest timestamp (NOT attempted)
- Skipped by design to avoid introducing heuristic joins without explicit specification.
