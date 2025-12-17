#!/usr/bin/env python3
"""Test that different presets produce different results."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from services.fusion_api.app import map_sliders_to_gaze_features

# Test presets
presets = {
    'focused': {'focus': 0.85, 'exploration': 0.10, 'effort': 0.40, 'quality': 0.30},
    'exploratory': {'focus': 0.45, 'exploration': 0.85, 'effort': 0.20, 'quality': 0.30},
    'hesitant': {'focus': 0.40, 'exploration': 0.60, 'effort': 0.15, 'quality': 0.20},
    'effortful': {'focus': 0.85, 'exploration': 0.25, 'effort': 0.90, 'quality': 0.20},
}

print("=" * 80)
print("Testing Gaze Feature Mapping")
print("=" * 80)

for preset_name, slider_values in presets.items():
    features = map_sliders_to_gaze_features(**slider_values)
    print(f"\n{preset_name.upper()} Preset:")
    print(f"  Sliders: focus={slider_values['focus']:.2f}, exploration={slider_values['exploration']:.2f}, effort={slider_values['effort']:.2f}")
    print(f"  Key features:")
    print(f"    focused_score: {features['focused_score']:.3f}")
    print(f"    exploratory_score: {features['exploratory_score']:.3f}")
    print(f"    effortful_score: {features['effortful_score']:.3f}")
    print(f"    hesitant_score: {features['hesitant_score']:.3f}")
    print(f"    fixation_ratio: {features['fixation_ratio']:.3f}")
    print(f"    gaze_dispersion: {features['gaze_dispersion']:.1f}")
    print(f"    saccade_ratio: {features['saccade_ratio']:.3f}")
    print(f"    gaze_event_duration_mean: {features['gaze_event_duration_mean']:.1f}")

print("\n" + "=" * 80)
print("Expected behavior:")
print("  - Focused preset should have high focused_score, low exploratory_score")
print("  - Exploratory preset should have low focused_score, high exploratory_score")
print("  - Hesitant preset should have high hesitant_score")
print("  - Effortful preset should have high effortful_score")
print("=" * 80)
