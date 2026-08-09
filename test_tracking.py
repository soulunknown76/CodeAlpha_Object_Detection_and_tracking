"""
Unit test for SORT Tracker algorithm functionality.
"""

import numpy as np
from sort_tracker import Sort, calculate_iou


def test_iou_calculation():
    box1 = np.array([[10, 10, 50, 50]])
    box2 = np.array([[10, 10, 50, 50]])
    box3 = np.array([[100, 100, 150, 150]])

    iou_same = calculate_iou(box1, box2)
    assert np.isclose(iou_same[0, 0], 1.0), f"Expected 1.0, got {iou_same}"

    iou_diff = calculate_iou(box1, box3)
    assert np.isclose(iou_diff[0, 0], 0.0), f"Expected 0.0, got {iou_diff}"
    print("[OK] test_iou_calculation passed.")


def test_sort_tracker_persistence():
    tracker = Sort(max_age=5, min_hits=1, iou_threshold=0.3)

    # Frame 1: Object detected at (10, 10, 50, 50)
    det1 = np.array([[10, 10, 50, 50, 0.9, 0]])
    tracks1 = tracker.update(det1)
    assert len(tracks1) == 1, f"Expected 1 track, got {len(tracks1)}"
    assigned_id = tracks1[0][4]

    # Frame 2: Object moves slightly to (12, 12, 52, 52)
    det2 = np.array([[12, 12, 52, 52, 0.88, 0]])
    tracks2 = tracker.update(det2)
    assert len(tracks2) == 1, f"Expected 1 track, got {len(tracks2)}"
    assert tracks2[0][4] == assigned_id, f"Track ID changed from {assigned_id} to {tracks2[0][4]}"

    print(f"[OK] test_sort_tracker_persistence passed (ID persistence verified for ID: {assigned_id}).")


if __name__ == "__main__":
    test_iou_calculation()
    test_sort_tracker_persistence()
    print("[OK] All SORT tracker unit tests passed successfully!")
