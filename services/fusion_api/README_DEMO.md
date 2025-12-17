# Password-Gaze Fusion Demo

A FastAPI web demo for testing password-gaze fusion inference.

## 🚀 Quick Start

1. **Start the FastAPI server:**
   ```bash
   cd services/fusion_api
   python3 app.py
   ```
   Or using uvicorn directly:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```

2. **Open the demo page:**
   - Navigate to: `http://localhost:8000/demo`
   - Or use the health endpoint: `http://localhost:8000/health`

## 📍 Endpoints

### Health Check
- **URL:** `GET /health`
- **Response:** `{"status": "ok"}`

### Demo Page
- **URL:** `GET /demo`
- **Response:** HTML page with interactive demo

### Analyze Endpoint
- **URL:** `POST /analyze`
- **Request Body:**
  ```json
  {
    "password": "Abc123!!",
    "focus": 0.8,
    "exploration": 0.2,
    "effort": 0.9,
    "quality": 0.2
  }
  ```
- **Response:**
  ```json
  {
    "final_strategy": "effortful",
    "confidence": 0.8235,
    "alpha": 0.8,
    "p_final": {
      "focused": 0.1,
      "exploratory": 0.05,
      "hesitant": 0.05,
      "effortful": 0.8
    },
    "p_gaze": {...},
    "p_password": {...},
    "pw_features": {...},
    "recommendation": "..."
  }
  ```

## 🧪 Test Cases

### Password Test Cases (Use Preset Buttons)

1. **Focused-like:** `password`
   - Simple, lowercase-only password
   - Expected: Lower `p_password` for effortful, higher for focused

2. **Hesitant-like:** `password1234`
   - Lowercase with long numeric suffix
   - Expected: Higher hesitant score in `p_password`

3. **Exploratory-like:** `Abcd2025xy`
   - Mixed case with digits in middle
   - Expected: Balanced `p_password` distribution

4. **Effortful-like:** `Abc123!!`
   - Mixed case, digits, special characters
   - Expected: Higher effortful score in `p_password`

### Slider Presets

#### Focused Preset
- **Focus:** 0.85
- **Exploration:** 0.10
- **Effort:** 0.40
- **Quality:** 0.30
- **Password:** `password`

#### Exploratory Preset
- **Focus:** 0.45
- **Exploration:** 0.85
- **Effort:** 0.20
- **Quality:** 0.30
- **Password:** `Abcd2025xy`

#### Hesitant Preset
- **Focus:** 0.40
- **Exploration:** 0.60
- **Effort:** 0.15
- **Quality:** 0.20
- **Password:** `password1234`

#### Effortful Preset
- **Focus:** 0.85
- **Exploration:** 0.25
- **Effort:** 0.90
- **Quality:** 0.20
- **Password:** `Abc123!!`

## 🔍 Expected Observations

### Same Password, Different Sliders

**Test:** Use password `Abc123!!` with different presets

1. **Exploratory Preset vs Effortful Preset:**
   - **Exploratory:** `final_strategy` likely "exploratory" or "focused"
   - **Effortful:** `final_strategy` likely "effortful"
   - **Observation:** `p_final` distribution shifts significantly
   - **Reason:** Gaze features (mapped from sliders) dominate when alpha is high

### Same Sliders, Different Passwords

**Test:** Use Effortful Preset with different passwords

1. **Password:** `password`
   - `p_password` shows lower effortful score
   - `final_strategy` may differ from "effortful" if password signal is strong

2. **Password:** `Abc123!!`
   - `p_password` shows higher effortful score
   - `final_strategy` more likely to be "effortful"
   - **Observation:** `p_password` values change significantly, affecting `p_final`

### Quality Slider Impact (Alpha)

**Test:** Same password and sliders, vary `quality` slider

1. **Quality = 0.1:**
   - `alpha` ≈ 0.32 (minimum: 0.3)
   - `p_final` closer to `p_password` (more weight on password)
   - **Observation:** Password features have more influence

2. **Quality = 0.9:**
   - `alpha` ≈ 0.9 (maximum: 0.9)
   - `p_final` closer to `p_gaze` (more weight on gaze)
   - **Observation:** Gaze features dominate the fusion

**Formula:** `alpha = clip(4.0 * quality, 0.3, 0.9)`

## 🔒 Privacy & Security

- ✅ **No password storage:** Passwords are only processed in-memory
- ✅ **No password logging:** Request bodies are never logged
- ✅ **No password in responses:** All responses exclude password strings
- ✅ **Error handling:** Error messages never expose passwords

## 📊 Understanding the Outputs

### `p_final`
Final fused probabilities combining gaze and password signals:
```
p_final[strategy] = alpha * p_gaze[strategy] + (1 - alpha) * p_password[strategy]
```

### `alpha`
Fusion weight determined by gaze quality:
- Range: [0.3, 0.9]
- Higher quality → higher alpha → more weight on gaze
- Lower quality → lower alpha → more weight on password

### `pw_features`
Abstract password features (non-reversible):
- `pw_len_total`: Total length
- `pw_n_lower`, `pw_n_upper`, `pw_n_digit`, `pw_n_special`: Character type counts
- `pw_char_type_count`: Number of distinct character types (1-4)
- `pw_has_mixed_case`: Boolean
- `pw_starts_with_letter`, `pw_ends_with_digit`: Boolean
- `pw_max_run_digit`, `pw_max_run_alpha`, `pw_max_run_special`: Maximum consecutive runs

### `recommendation`
Strategy-specific advice based on password features and final strategy.

## 🧪 Running Tests

```bash
cd services/fusion_api
pytest tests/test_demo_no_plaintext.py -v
```

Tests verify:
- No plaintext passwords in API responses
- Required fields are present
- Password features are abstract only

## 📝 Example cURL

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "password": "Abc123!!",
    "focus": 0.85,
    "exploration": 0.25,
    "effort": 0.90,
    "quality": 0.20
  }'
```

## 🎯 Demo Usage Tips

1. **Start with presets:** Click preset buttons to see different combinations
2. **Compare passwords:** Keep sliders fixed, change password to see `p_password` changes
3. **Compare sliders:** Keep password fixed, change presets to see `p_gaze` impact
4. **Adjust quality:** Vary quality slider to see alpha and fusion behavior
5. **Check JSON:** View full response JSON to see all probabilities



