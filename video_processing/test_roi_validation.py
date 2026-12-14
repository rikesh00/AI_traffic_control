
from roi_manager import ROIManager
import numpy as np

# Load the existing valid ROI
roi_manager = ROIManager("roi_lane1.json")

# Create a frame with the same dimensions as Lane 1 video
valid_frame = np.zeros((464, 832, 3), dtype=np.uint8)

# Test 1: Correct dimensions
try:
    roi_manager.validate_frame(valid_frame)
    print("Test 1 PASSED: Valid ROI accepted.")
except ValueError as error:
    print("Test 1 FAILED:", error)


# Test 2: Incorrect frame dimensions
invalid_frame = np.zeros((200, 300, 3), dtype=np.uint8)

try:
    roi_manager.validate_frame(invalid_frame)
    print("Test 2 FAILED: Invalid ROI was accepted.")
except ValueError as error:
    print("Test 2 PASSED: Invalid ROI rejected.")
    print("Reason:", error)


print("ROI validation tests completed.")
